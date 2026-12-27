"""Fixed pass 14. Compare gauge gradients and matched head-dropout directions."""

import argparse
import itertools
from time import monotonic

import numpy as np
import pandas as pd
import torch
from gate_audit import HERE, PRIOR, RUN, Gauge, checkpoint, overlap, setup, warm
from gate_summary import emit


def vectors(model, params, gate, state, week, rng, held, gold):
    s = gate.s
    cut = gate.windows[week - 1]
    seen = int(gate.y[cut].isfinite().sum())
    with torch.set_grad_enabled(seen > 0):
        z, state = overlap(model, s.domain.forcing, s.domain.attributes, cut, state)
    h = torch.cat(held, dim=1)
    held.clear()
    if not seen:
        return None, state
    arr = []
    for draw in range(3):
        if draw:
            mask = (torch.rand(h.shape, generator=rng) >= 0.1).float() / 0.9
            z = (
                model.network.head(h * mask).squeeze(-1) * model.output_std
                + model.output_mean
            )
        _, _, loss = gate.score(z, cut)
        grad = torch.autograd.grad(loss, params, retain_graph=draw < 2)
        flat = torch.cat([g.reshape(-1) for g in grad]).double().numpy()
        original = gold.loc[(gate.id, week, draw), :]
        assert np.isclose(float(loss.detach()), original.loss, atol=1e-11, rtol=1e-8)
        assert int(np.linalg.norm(flat) == 0) == original.zero
        if draw == 0:
            assert np.isclose(
                np.linalg.norm(flat), original.norm, rtol=1e-8, atol=1e-11
            )
        arr.append(flat)
    return np.stack(arr), state


def week_metrics(week, rows, labels, ids):
    # rows are [draw, gauge, parameter].
    norm = np.linalg.norm(rows, axis=-1)
    supported = norm > np.maximum(1e-12, 1e-7 * norm.max(axis=1, keepdims=True))
    unit = np.divide(
        rows, norm[..., None], out=np.zeros_like(rows), where=norm[..., None] > 0
    )
    total = rows.sum(axis=1)
    denom = np.linalg.norm(total, axis=1)
    assert (denom > 0).all()
    joint = total / denom[:, None]
    cosine = np.einsum("dgp,dp->dg", unit, joint)
    clip = np.minimum(1, 1 / (denom + 1e-6))
    gauges = []
    intervals = []
    align = []
    for d in range(3):
        ok = supported[d]
        a = unit[d, ok]
        pairs = (a @ a.T)[np.triu_indices(len(a), 1)]
        for j, gauge in enumerate(ids):
            if labels[j]:
                gauges.append(
                    {
                        "week": week,
                        "gauge": gauge,
                        "labels": int(labels[j]),
                        "draw": d,
                        "norm": float(norm[d, j]),
                        "supported": int(ok[j]),
                        "cosine": float(cosine[d, j]),
                        "clipped_norm": float(clip[d] * norm[d, j]),
                        "opposed": int(ok[j] and cosine[d, j] < 0),
                        "leading": int(j == norm[d].argmax()),
                    }
                )
        intervals.append(
            {
                "week": week,
                "draw": d,
                "clip_value": float(clip[d]),
                "aggregate": float(denom[d]),
                "total_norm": float(norm[d].sum()),
                "active": int(ok.sum()),
                "opposed": int((cosine[d, ok] < 0).sum()),
                "pairs": len(pairs),
                "negative_pairs": int((pairs < 0).sum()),
                "effective": float(norm[d].sum() ** 2 / (norm[d] @ norm[d])),
                "dominance": float(norm[d].max() / norm[d].sum()),
            }
        )
    for d, e in itertools.combinations(range(3), 2):
        ok = supported[d] & supported[e]
        by_gauge = np.einsum("gp,gp->g", unit[d], unit[e])
        align.append(
            {
                "week": week,
                "left": d,
                "right": e,
                "aggregate_cos": float(joint[d] @ joint[e]),
                "shared": int(ok.sum()),
                "opposing": int((by_gauge[ok] < 0).sum()),
            }
        )
    return gauges, intervals, align


def run(resume):
    path = HERE / ".vector.pt"
    begin = monotonic()
    pairs, m = setup()
    m.load_state_dict(
        torch.load(RUN / "pass14.pt", map_location="cpu", weights_only=True)
    )
    m.eval()
    gs = [Gauge(s, t) for s, t in pairs]
    params = tuple(m.parameters())
    ids = [g.id for g in gs]
    size = sum(p.numel() for p in params)
    original = (
        pd.read_csv(HERE / "frozen_14_weekly.csv.gz", dtype={"gauge": str})
        .set_index(["gauge", "week", "draw"])
        .sort_index()
    )
    rnd = [torch.Generator().manual_seed(6553 + 107 * j) for j in range(len(gs))]
    if resume:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        first = ck["week"] + 1
        states = ck["states"]
        gauges, intervals, alignment = ck["summaries"]
        for r, st in zip(rnd, ck["rnd"]):
            r.set_state(st)
    else:
        first = 1
        states = [warm(m, g.s, g.windows[0].start - PRIOR) for g in gs]
        gauges, intervals, alignment = [], [], []
    held = []
    hook = m.network.dropout.register_forward_pre_hook(
        lambda module, args: held.append(args[0])
    )
    try:
        for week in range(first, len(gs[0].windows) + 1):
            rows = np.zeros((3, len(gs), size))
            labels = []
            for j, g in enumerate(gs):
                y = g.y[g.windows[week - 1]]
                labels.append(int(y.isfinite().sum()))
                local, states[j] = vectors(
                    m, params, g, states[j], week, rnd[j], held, original
                )
                if local is not None:
                    rows[:, j, :] = local
            a, b, c = week_metrics(week, rows, labels, ids)
            gauges.extend(a)
            intervals.extend(b)
            alignment.extend(c)
            if week % 26 == 0 or week in (1, 2, 522):
                checkpoint(
                    path,
                    {
                        "week": week,
                        "states": states,
                        "rnd": [r.get_state() for r in rnd],
                        "summaries": [gauges, intervals, alignment],
                    },
                )
                print(
                    "week", week, "seconds", round(monotonic() - begin, 1), flush=True
                )
    finally:
        hook.remove()
    for label, rows in (
        ("gauge", gauges),
        ("week", intervals),
        ("alignment", alignment),
    ):
        pd.DataFrame(rows).to_csv(
            HERE / f"vector_{label}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
    path.unlink()


def summarize():
    a, b, c = [
        pd.read_csv(HERE / f"vector_{key}.csv.gz", dtype={"gauge": str})
        for key in ("gauge", "week", "alignment")
    ]
    assert len(a) == 3790 * 3 and len(b) == len(c) == 522 * 3
    rows = []
    detail = []
    for draw, g in a.groupby("draw"):
        x = b[b.draw == draw]
        top = g.nlargest(38, "norm")
        ok = g[g.supported == 1]
        sufficient = ok[ok.labels >= 84]
        rows.append(
            {
                "draw": draw,
                "weeks": len(x),
                "clipped": int((x.clip_value < 1).sum()),
                "supported": len(ok),
                "opposed": int(ok.opposed.sum()),
                "opposed_pct": 100 * ok.opposed.mean(),
                "supported_84": len(sufficient),
                "opposed_84_pct": 100 * sufficient.opposed.mean(),
                "weeks_mixed": int((x.opposed > 0).sum()),
                "negative_pair_pct": 100 * x.negative_pairs.sum() / x.pairs.sum(),
                "median_effective": x.effective.median(),
                "dominant": int((x.dominance > 0.5).sum()),
                "top_raw_pct": 100 * top.norm.sum() / g.norm.sum(),
                "top_clipped_pct": 100 * top.clipped_norm.sum() / g.clipped_norm.sum(),
            }
        )
        for outlet, f in g.groupby("gauge"):
            detail.append(
                {
                    "draw": draw,
                    "gauge": outlet,
                    "supported": int(f.supported.sum()),
                    "opposed": int(f.opposed.sum()),
                    "share_raw_pct": 100 * f.norm.sum() / g.norm.sum(),
                    "share_clipped_pct": 100
                    * f.clipped_norm.sum()
                    / g.clipped_norm.sum(),
                }
            )
    geom = pd.DataFrame(rows)
    by_gauge = pd.DataFrame(detail)
    agreement = (
        c.assign(reverse=c.aggregate_cos < 0)
        .groupby(["left", "right"], as_index=False)
        .agg(
            weeks=("week", "size"),
            median_cosine=("aggregate_cos", "median"),
            opposing_weeks=("reverse", "sum"),
            paired_gauges=("shared", "sum"),
            opposed_gauges=("opposing", "sum"),
        )
    )
    bounds = pd.read_csv(HERE / "concentration_gauges.csv", dtype={"gauge": str})
    ref = by_gauge[by_gauge.draw == 0].merge(
        bounds[bounds.pass_count == 14], on="gauge", validate="one_to_one"
    )
    assert len(ref) == 8
    assert ref.share_clipped_pct.between(
        ref.postclip_min_pct - 1e-6, ref.postclip_max_pct + 1e-6
    ).all()
    np.testing.assert_allclose(ref.share_raw_pct, ref.share_grad_pct, rtol=1e-8)
    for k, q in (("summary", geom), ("gauges", by_gauge), ("agreement", agreement)):
        emit("vector_" + k, q)
        print(q.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(1)
    if not opts.summarize:
        run(opts.resume)
    summarize()
