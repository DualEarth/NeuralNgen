"""Separate errors from stale prefix states and truncated history gradients."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from cache_drift import TRAIN, prepare, start_model
from inventory import CACHE, HERE, PILOT, WARM

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import loss_contribution

# One window per contiguous block of six weeks. Distinct from cache_drift samples.
SAMPLES = tuple(6 * np.arange(24) + np.random.default_rng(311).integers(6, size=24))
MAX_CONTEXT = 672


@torch.no_grad()
def chronological(model, weather, attrs, points):
    """Collect the state just before each requested timestamp, starting cold."""
    states = {}
    state = None
    last = 0
    for stop in sorted(points):
        for cut in tr._chunks(last, stop):
            _, state = model.signed_runoff(weather[:, cut], attrs, state)
        states[stop] = state
        last = stop
    return states


def objective(model, x, a, w, label, scale, counts, kernel, window, context, initial):
    """Differentiate the same weekly residual, retaining all extra context."""
    width = window.stop - window.start
    start = window.start - context
    depth = model if kernel is not None else model.signed_runoff
    # Link the target to its own prefix graph. Detach only at context start.
    if context:
        past, state = depth(x[:, start : window.start], a, initial)
    else:
        state = initial
    local, _ = depth(x[:, window], a, state)
    if kernel is None:
        pred = w @ local.double()
    else:
        k = kernel.size(1)
        history = torch.cat([past[:, 1 - k :], local], dim=1)
        weighted = w @ history.double()
        pred = (weighted.unfold(1, k, 1) * kernel.flip(-1)[:, None, :]).sum(-1)
    assert pred.shape == (w.size(0), width)
    loss = 144 * loss_contribution(pred, label, scale, counts)
    g = torch.cat(
        [v.reshape(-1) for v in torch.autograd.grad(loss, model.parameters())]
    ).double()
    return {
        "gradient": g,
        "state": torch.stack(state).flatten(1).detach().double(),
        "pred": pred.detach(),
        "local": local.detach().double(),
        "loss": float(loss.detach()),
    }


def cosine(p, q):
    return float(torch.nn.functional.cosine_similarity(p, q, dim=0))


def relative(p, q):
    return float((p - q).norm() / q.norm())


def compare(prior, checkpoints, x, a, w, y, kernels):
    stage = "refine" if prior == 144 else "warm"
    lengths = (47 if stage == "refine" else 0, 168, 336, MAX_CONTEXT)
    folder = CACHE / "drift" / str(prior)
    model = start_model(prior).eval()
    sd = torch.stack([v[v.isfinite()].std(unbiased=False) for v in y])
    counts = y.isfinite().sum(1, keepdim=True)
    kernel = torch.as_tensor(kernels, dtype=torch.double) if stage == "refine" else None
    scale = sd[:, None] + 0.01 if stage == "refine" else model.output_std
    windows = tr._training_windows(TRAIN)
    points = {windows[i].start - length for length in lengths for i in SAMPLES}
    assert min(points) >= 0
    older = chronological(model, x, a, points)
    for step in checkpoints:
        target = folder / f"context_{step:03d}.csv"
        if target.exists():
            continue
        start = time.monotonic()
        model.load_state_dict(
            torch.load(folder / f"{step:03d}.pt", map_location="cpu", weights_only=True)
        )
        fresh = chronological(model, x, a, points)
        rows = []
        for j, i in enumerate(SAMPLES, 1):
            window = windows[i]
            label = y[:, window.start - WARM : window.stop - WARM]
            assert label.isfinite().any()
            reference = None
            for length in reversed(lengths):
                args = (model, x, a, w, label, scale, counts, kernel, window, length)
                clock = window.start - length
                current = objective(*args, fresh[clock])
                stale = objective(*args, older[clock])
                if reference is None:
                    reference = current
                # Fresh states always traverse the entire forcing history.
                # Changing only gradient length should leave predictions intact.
                torch.testing.assert_close(
                    current["pred"], reference["pred"], rtol=1e-5, atol=1e-7
                )
                d = (stale["state"] - current["state"]).square().mean(1).sqrt()
                shift = (stale["pred"] - current["pred"]).square().mean(1).sqrt() / sd
                local = (
                    w @ (stale["local"] - current["local"]).square().mean(1)
                ).sqrt() / sd
                full, exact, cached = (
                    b["gradient"] for b in (reference, current, stale)
                )
                row = {
                    "prior": prior,
                    "stage": stage,
                    "updates": step,
                    "window": i,
                    "width": window.stop - window.start,
                    "context": length,
                    "label_gauges": int(label.isfinite().any(1).sum()),
                    "fresh_loss": current["loss"],
                    "cached_loss": stale["loss"],
                    "fresh_norm": float(exact.norm()),
                    "cached_norm": float(cached.norm()),
                    "h_rms": float(d[0]),
                    "c_rms": float(d[1]),
                    "median_prediction_change_sd": float(np.median(shift)),
                    "max_prediction_change_sd": float(shift.max()),
                    "median_local_change_sd": float(np.median(local)),
                    "stale_cosine": cosine(cached, exact),
                    "stale_relative_error": relative(cached, exact),
                    "truncation_cosine": cosine(exact, full),
                    "truncation_relative_error": relative(exact, full),
                    "combined_cosine": cosine(cached, full),
                    "combined_relative_error": relative(cached, full),
                    **{g: float(delta) for g, delta in zip(PILOT, shift)},
                }
                rows.append(row)
            if j % 4 == 0:
                print(prior, step, j, round(time.monotonic() - start, 1), flush=True)
        frame = pd.DataFrame(rows)
        assert np.isfinite(frame.select_dtypes("number").values).all()
        frame.to_csv(target, index=False)
        print(
            frame.groupby("context")[
                [
                    "stale_cosine",
                    "stale_relative_error",
                    "truncation_cosine",
                    "combined_cosine",
                    "median_prediction_change_sd",
                ]
            ]
            .median()
            .round(4)
            .to_string(),
            flush=True,
        )


def summarize():
    data = pd.concat(
        pd.read_csv(p) for p in sorted((CACHE / "drift").glob("*/context_*.csv"))
    )
    key = ["prior", "updates", "context"]
    assert not data.duplicated(key + ["window"]).any()
    data = data.sort_values(key + ["window"])
    data.to_csv(HERE / "context_audit.csv", index=False, float_format="%.9g")
    rows = []
    for info, panel in data.groupby(key):
        shift = panel[list(PILOT)].to_numpy()
        rows.append(
            dict(zip(key, info))
            | {
                "windows": len(panel),
                "median_change_sd": np.median(shift),
                "p90_change_sd": np.quantile(shift, 0.9),
                "fraction_under_05_sd": np.mean(shift < 0.05),
                "h_rms": panel.h_rms.median(),
                "c_rms": panel.c_rms.median(),
                **{
                    c: panel[c].median()
                    for c in panel.columns
                    if c.endswith(("_cosine", "_relative_error"))
                },
                "bad_stale": (panel.stale_cosine < 0.9).sum(),
                "bad_truncation": (panel.truncation_cosine < 0.9).sum(),
                "bad_combined": (panel.combined_cosine < 0.9).sum(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "context_summary.csv", index=False, float_format="%.9g")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior", type=int, nargs="+", choices=[0, 72, 144], default=[72, 144, 0]
    )
    parser.add_argument(
        "--updates",
        type=int,
        nargs="+",
        choices=[0, 18, 36, 72, 108, 144],
        default=[72, 144],
    )
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize()
    else:
        data = prepare()
        for prior in args.prior:
            compare(prior, args.updates, *data)
