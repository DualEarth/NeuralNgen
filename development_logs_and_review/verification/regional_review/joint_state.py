"""Separate a stale entering state from the change of state caused by one step."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch
from joint import CONTEXT, OUT, RATE, WIDTH, Data, assign, closest_step, flatten
from joint_summary import TOL, compare, emit, pair, read

from neuralngen.distributed.data import new_regional_model


def directions(d, m, cut, state, values, params, theta):
    n = d.labels[:, cut].isfinite().sum(1).numpy()
    if d.separate:
        g = d.single_gradients(m, cut, state, n, params, len(theta))
    else:
        g = np.zeros((len(n), len(theta)))
        for j in np.flatnonzero(n):
            g[j] = flatten(
                torch.autograd.grad(values[j], params, retain_graph=True)
            ).numpy()
    lengths = np.linalg.norm(g, axis=1)
    use = (n >= WIDTH // 2) & (lengths > max(1e-12, 1e-7 * lengths.max()))
    return g[use]


@torch.no_grad()
def branches(d, m, theta, params, cut, boundary, rows, week, seed, gradients, cached):
    # The state advanced by the pre-step weights seeds the next
    # optimizer step. Start both alternatives at that same boundary.
    raw = flatten(params)
    step = (theta.double() - raw.double()).numpy()
    constrained, _, _ = closest_step(gradients, step)
    other = (theta.double() - torch.from_numpy(constrained)).float()
    future = slice(cut.stop, cut.stop + WIDTH)
    m.eval()
    for name, snapshot in [("adam", raw), ("projected", other)]:
        assign(params, snapshot)
        value, _, _, _ = d.current(m, future, boundary)
        for j, g in enumerate(d.gauges):
            rec = cached.loc[(week, g, name), :]
            next_loss = float(value[j])
            if name == "adam" and week < 52:
                actual = cached.loc[(week + 1, g, name), "before"]
                np.testing.assert_allclose(next_loss, actual, atol=1e-11, rtol=1e-9)
            rows.append(
                {
                    "path": "adam",
                    "method": name,
                    "state": "boundary",
                    "seed": seed,
                    "week": week,
                    "gauge": g,
                    "before_next": rec.before_next,
                    "after_next": next_loss,
                    "original_after": rec.after_next,
                    "labels": rec.labels,
                    "following_labels": rec.following_labels,
                    "before": rec.before,
                }
            )
    assign(params, raw)


def replay(seed, mode):
    start = monotonic()
    d = Data(seed != 101 and mode == "adam")
    torch.random.default_generator.manual_seed(seed)
    m = new_regional_model(d.studies)
    m.network.dropout.p = 0 if mode == "adam" else 0.1
    opt = torch.optim.Adam(m.parameters(), lr=RATE)
    state = d.prefix(m, d.p.start - CONTEXT)
    z = read("gauge", [mode], [seed])
    stored = z[z.state == "carry"].set_index(["week", "gauge", "method"])
    next_week = []
    params = tuple(m.parameters())
    z = z[z.method == "adam"]
    cols = ["week", "gauge"]
    keep = (
        z[z.state == "refreshed"]
        .merge(
            z[z.state == "carry"],
            on=cols,
            suffixes=("_refresh", "_carry"),
            validate="one_to_one",
        )
        .set_index(cols)
    )
    rows = []
    for week, cut in enumerate(d.w, 1):
        check = week in (13, 26, 39, 52)
        if check:
            stale = state
            old = d.prefix(m, cut.start - CONTEXT)
            pre, _ = d.diagnose(m, cut, old)
        m.train()
        opt.zero_grad(set_to_none=True)
        values, h, _, _ = d.current(m, cut, state)
        if mode == "adam":
            theta = flatten(params)
            G = directions(d, m, cut, state, values, params, theta)
        values.sum().backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        state = h
        if mode == "adam":
            branches(d, m, theta, params, cut, h, next_week, week, seed, G, stored)
        if not check:
            continue
        conditional, _ = d.diagnose(m, cut, old)
        new = d.prefix(m, cut.start - CONTEXT)
        post, _ = d.diagnose(m, cut, new)
        for j, g in enumerate(d.gauges):
            cached = keep.loc[(week, g), :]
            idx = d.index[j]
            shifts = {}
            for t, name in enumerate(("hidden", "cell")):
                r = old[t][:, idx]
                denom = max(1e-12, float(r.norm()))
                shifts[name + "_stale"] = float((r - stale[t][:, idx]).norm()) / denom
                shifts[name + "_moved"] = float((r - new[t][:, idx]).norm()) / denom
            for c, (label, tail) in enumerate((("same", ""), ("following", "_next"))):
                old_prior = cached["before" + tail + "_refresh"]
                old_post = cached["after" + tail + "_refresh"]
                np.testing.assert_allclose(
                    [pre[c, j], conditional[c, j]],
                    [old_prior, old_post],
                    rtol=1e-9,
                    atol=1e-11,
                )
                a = cached["before" + tail + "_carry"]
                b = cached["after" + tail + "_carry"]
                rows.append(
                    {
                        "seed": seed,
                        "path": mode,
                        "week": week,
                        "gauge": g,
                        "target": label,
                        "carry_before": a,
                        "carry_after": b,
                        "fixed_before": pre[c, j],
                        "fixed_after": conditional[c, j],
                        "rebuilt_after": post[c, j],
                        "gain_carry": a - b,
                        "gain_fixed": pre[c, j] - conditional[c, j],
                        "gain_rebuilt": pre[c, j] - post[c, j],
                        **shifts,
                    }
                )
        print(mode, seed, week, round(monotonic() - start, 1), flush=True)
    if next_week:
        t = pd.DataFrame(next_week)
        assert len(t) == 2 * 8 * 52
        t.to_csv(
            OUT / f"boundary_{seed}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
    df = pd.DataFrame(rows)
    assert len(df) == 64
    df.to_csv(OUT / f"rebuild_{mode}_{seed}.csv", index=False, float_format="%.12g")


def summarize():
    data = pd.concat(
        [
            pd.read_csv(f, dtype={"gauge": str})
            for f in sorted(OUT.glob("rebuild_*.csv"))
        ]
    )
    rows = []
    for (path, seed, target), g in data.groupby(["path", "seed", "target"]):
        row = {
            "path": path,
            "seed": seed,
            "target": target,
            "pairs": len(g),
            "stale_shift_pct": 100
            * (g.fixed_before - g.carry_before).abs().sum()
            / g.carry_before.sum(),
            "moved_shift_pct": 100
            * (g.rebuilt_after - g.fixed_after).abs().sum()
            / g.fixed_after.sum(),
            "median_stale_cell": g.cell_stale.median(),
            "median_moved_cell": g.cell_moved.median(),
        }
        for mode, base in [
            ("carry", g.carry_before),
            ("fixed", g.fixed_before),
            ("rebuilt", g.fixed_before),
        ]:
            gain = g["gain_" + mode]
            row[mode + "_reductions"] = int((gain > TOL).sum())
            row[mode + "_loss_drop_pct"] = 100 * gain.sum() / base.sum()
            if mode != "rebuilt":
                opposed = ((gain > TOL) & (g.gain_rebuilt < -TOL)) | (
                    (gain < -TOL) & (g.gain_rebuilt > TOL)
                )
                row[mode + "_opposed"] = int(opposed.sum())
        rows.append(row)
    emit("state_effect", pd.DataFrame(rows), True)
    files = sorted(OUT.glob("boundary_*.csv.gz"))
    if files:
        changes = pd.concat(
            [pd.read_csv(file, dtype={"gauge": str}) for file in files],
            ignore_index=True,
        )
        output = []
        pairs = pair(changes)
        for tag, p in list(pairs.groupby("seed")) + [("all", pairs)]:
            row = {"seed": tag, **compare(p, "following", True)}
            valid = p.following_labels_adam > 0
            for k in ["adam", "projected"]:
                orig = p["original_after_" + k][valid]
                new = p["after_next_" + k][valid]
                before = p["before_next_" + k][valid]
                flags = (before - new) > TOL
                row[k + "_hits"] = int(flags.sum())
                row[k + "_flips"] = int((flags != ((before - orig) > TOL)).sum())
                row[k + "_shift_pct"] = 100 * (orig - new).abs().sum() / new.sum()
            output.append(row)
        emit("boundary", pd.DataFrame(output), True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["adam", "dropout", "summary"])
    p.add_argument("--seed", type=int, default=101)
    opts = p.parse_args()
    torch.set_num_threads(1)
    if opts.mode == "summary":
        summarize()
    else:
        replay(opts.seed, opts.mode)


if __name__ == "__main__":
    main()
