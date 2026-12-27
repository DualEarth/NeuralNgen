"""Check the new chronological overlap against uninterrupted and stale replay."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import pandas as pd
import response_fit as fit
import search
import torch
from context import SAMPLES, cosine, relative
from inventory import CACHE, HERE, PILOT, ROOT, SOURCE, panels
from panels import Arrays, panel_case

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import loss_contribution

PROBES = tuple(int(i) for i in SAMPLES[1::2])
PARENT = ROOT / "runs/regional_v11/trials/pilot_short_carried_101_51"
SEED = 101


def case():
    import json

    sources = json.loads(SOURCE.read_text())["train"]
    assert set(PILOT) <= sources.keys()
    records, taps = zip(*(panel_case(sources[g], g, "short") for g in PILOT))
    data = Arrays(records, torch.cat(taps, dim=1), "cpu")
    assert tuple(data.gauges) == PILOT and len(data.index) == 116
    for j, row in enumerate(panels(PILOT)):
        torch.testing.assert_close(
            row["weather"], data.weather[j], rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            row["targets"][data.train],
            data.observed[j, data.train],
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
    return data


def make(data, recipe, prior):
    torch.manual_seed(SEED)
    model = search.initialize(data, recipe, "cpu")
    if prior:
        weights = torch.load(
            PARENT / f"pass{prior}.pt", weights_only=True, map_location="cpu"
        )
        for k in ("input_mean", "input_std", "output_mean", "output_std"):
            torch.testing.assert_close(getattr(model, k), weights[k])
        model.load_state_dict(weights)
    return model


def frame(data, recipe, model):
    x, a = search.draw(data, recipe, model)
    windows = tr._training_windows(data.train)
    spans = [slice(w.start - recipe.prior, w.stop - recipe.prior) for w in windows]
    assert len(windows) == 144 and spans[0].start == 408
    return x, a, windows, spans


def paired_max(x, y):
    return max(float((u - v).abs().max()) for u, v in zip(x, y))


def assess(model, state, x, a, w, recipe, operator, batch, i):
    model.eval()
    rows, counts, scale = batch
    y = rows[i][1]
    q, after = search.advance(model, x, a, state, w, recipe)
    if recipe.state == "carry":
        assert not any(s.requires_grad for s in after)
    pred = operator(q.clamp_min(0), w.stop - w.start)
    loss = len(rows) * loss_contribution(pred, y, scale, counts)
    gradient = torch.cat(
        [v.flatten() for v in torch.autograd.grad(loss, model.parameters())]
    ).double()
    return pred.detach(), gradient, float(loss.detach())


def fixed(data, recipe):
    """Forward identity and gradient through the split, using known pilot weights."""
    start = monotonic()
    model = make(data, recipe, 38).eval()
    x, a, windows, spans = frame(data, recipe, model)
    operator = search.projection(data, recipe.timing)
    batch = search.batches(data, recipe, model)
    old = fit._initial_states(model, x, a, spans)
    rows = []
    with torch.no_grad():
        state = None
        direct = []
        for cut in tr._chunks(0, data.train.stop):
            raw, state = model.signed_runoff(x[:, cut], a, state)
            direct.append(raw)
        truth = torch.cat(direct, dim=1)
        state = fit._initial_states(model, x, a, spans[:1])[0]
        for i, w in enumerate(windows):
            before = state
            q, state = search.advance(model, x, a, before, w, recipe)
            diff = (q - truth[:, w.start - recipe.prior : w.stop]).abs()
            rows.append(
                {
                    "window": i,
                    "width": w.stop - w.start,
                    "prefix": w.start - recipe.prior,
                    "next_prefix": w.stop - recipe.prior,
                    "max_state_diff": paired_max(before, old[i]),
                    "max_depth_diff": float(diff.max()),
                    "max_target_diff": float(diff[:, recipe.prior :].max()),
                }
            )
            torch.testing.assert_close(
                q, truth[:, w.start - recipe.prior : w.stop], rtol=1e-5, atol=1e-7
            )
            assert paired_max(before, old[i]) == 0
        assert state[0].shape == (1, 116, 126)
    cache = replace(recipe, state="cache")
    for i in (0, 5, 43, 143):
        w = windows[i]
        p, g, _ = assess(model, old[i], x, a, w, recipe, operator, batch, i)
        q, h, _ = assess(model, old[i], x, a, w, cache, operator, batch, i)
        rows[i]["operator_max_diff"] = float((p - q).abs().max())
        rows[i]["gradient_norm"] = float(g.norm())
        rows[i]["split_gradient_error"] = relative(g, h)
        assert rows[i]["split_gradient_error"] < 1e-4
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "carry_fixed.csv", index=False, float_format="%.10g")
    print("fixed", round(monotonic() - start, 1), result.max().to_dict(), flush=True)


def capture(data, recipe, prior, folder):
    """Observe the real sequence of carry boundaries before their Adam steps."""
    model = make(data, recipe, prior)
    kernel = search.projection(data, recipe.timing)
    batch = search.batches(data, recipe, model)
    saved = search.advance
    windows = tr._training_windows(data.train)
    seen = []

    def observe(m, x, a, state, w, r):
        i = len(seen)
        assert w == windows[i] and not any(z.requires_grad for z in state)
        seen.append(i)
        if i in PROBES:
            torch.save(
                {"model": m.state_dict(), "state": state}, folder / f"state_{i}.pt"
            )
        return saved(m, x, a, state, w, r)

    rate = 0.002 * (0.05 + 0.95 * (1 + np.cos(np.pi * prior / 51)) / 2)
    optim = torch.optim.Adam(model.parameters(), lr=float(rate))
    rng = torch.Generator().manual_seed(SEED + 701)
    with patch.object(search, "advance", observe):
        stats = search.one_pass(data, recipe, model, kernel, batch, optim, rng)
    assert stats["updates"] == len(seen) == 144
    stats.update(prior=prior, rate=rate)
    pd.DataFrame([stats]).to_csv(folder / "steps.csv", index=False)
    print("captured", stats, flush=True)


def compare(data, recipe, prior, folder):
    start = monotonic()
    model = make(data, recipe, prior).eval()
    x, a, windows, spans = frame(data, recipe, model)
    batch = search.batches(data, recipe, model)
    kernel = search.projection(data, recipe.timing)
    sd = batch[2].flatten() - recipe.offset
    old = fit._initial_states(model, x, a, spans)
    for i in PROBES:
        dest = folder / f"metrics_{i:03d}.csv"
        if dest.exists():
            continue
        saved = torch.load(
            folder / f"state_{i}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(saved["model"])
        exact = fit._initial_states(model, x, a, spans[i : i + 1])[0]
        args = x, a, windows[i], recipe, kernel, batch, i
        p, g, loss = assess(model, exact, *args)
        rows = []
        for mode, state in (("carry", saved["state"]), ("pass_cache", old[i])):
            q, h, other = assess(model, state, *args)
            shift = (p - q).square().mean(1).sqrt() / sd
            dist = [
                float((m.double() - n.double()).square().mean().sqrt())
                for m, n in zip(state, exact)
            ]
            rows.append(
                {
                    "prior": prior,
                    "step": i,
                    "mode": mode,
                    "width": windows[i].stop - windows[i].start,
                    "hidden_rms": dist[0],
                    "cell_rms": dist[1],
                    "fresh_loss": loss,
                    "loss": other,
                    "fresh_norm": float(g.norm()),
                    "norm": float(h.norm()),
                    "cosine": cosine(h, g),
                    "relative_error": relative(h, g),
                    "median_change_sd": float(np.median(shift)),
                    **{k: float(v) for k, v in zip(PILOT, shift)},
                }
            )
        table = pd.DataFrame(rows)
        assert np.isfinite(table.select_dtypes("number").values).all()
        table.to_csv(dest, index=False)
        print(
            prior,
            i,
            round(monotonic() - start, 1),
            table.cosine.round(4).tolist(),
            flush=True,
        )


def summarize():
    directory = CACHE / "carry"
    steps = pd.concat(pd.read_csv(p) for p in sorted(directory.glob("*/steps.csv")))
    data = pd.concat(pd.read_csv(p) for p in sorted(directory.glob("*/metrics_*.csv")))
    assert not data.duplicated(["prior", "step", "mode"]).any()
    summary = []
    for (prior, mode), part in data.groupby(["prior", "mode"]):
        f = part[list(PILOT)].to_numpy()
        summary.append(
            {
                "prior": prior,
                "mode": mode,
                "windows": len(part),
                "median_change_sd": np.median(f),
                "p90_change_sd": np.quantile(f, 0.9),
                "fraction_under_05_sd": np.mean(f < 0.05),
                "median_cosine": part.cosine.median(),
                "min_cosine": part.cosine.min(),
                "median_relative_error": part.relative_error.median(),
                "median_hidden_rms": part.hidden_rms.median(),
                "median_cell_rms": part.cell_rms.median(),
            }
        )
    for name, frame in (
        ("steps", steps),
        ("audit", data),
        ("summary", pd.DataFrame(summary)),
    ):
        frame.to_csv(HERE / f"carry_{name}.csv", index=False, float_format="%.10g")
    print(frame.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--prior", type=int, nargs="*", default=[12, 38, 0])
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize()
    else:
        print("implementation", Path(search.__file__), flush=True)
        data = case()
        trial = search.Trial()
        assert (
            trial.state == "carry"
            and trial.head == "clamp"
            and trial.prior == 336
            and trial.jitter == 0
        )
        if args.fixed:
            fixed(data, trial)
        for prior in args.prior:
            out = CACHE / "carry" / str(prior)
            out.mkdir(exist_ok=True, parents=True)
            if not (out / "steps.csv").exists():
                capture(data, trial, prior, out)
            compare(data, trial, prior, out)
