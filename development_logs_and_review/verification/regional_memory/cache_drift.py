"""One-pass CPU sensitivity checks of stale states under weekly Adam updates."""

import argparse
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import response_fit as fit
import torch
from inventory import CACHE, FIT, HERE, N_FIT, PILOT, WARM, frozen, panels

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import loss_contribution
from neuralngen.distributed.owp import OWPLSTM

SEED = 101
TRAIN = slice(WARM, WARM + N_FIT)
CHECKS = (0, 18, 36, 72, 108, 144)
SAMPLES = (8, 32, 56, 80, 104, 128)
MODES = ("reset", "cached", "one", "four", "fresh")


def prepare():
    data = list(panels(PILOT))
    attrs = torch.cat([d["attributes"] for d in data])
    x = torch.cat(
        [
            d["weather"][None, : TRAIN.stop].expand(len(d["weights"]), -1, -1)
            for d in data
        ]
    )
    w = torch.block_diag(*(d["weights"][None] for d in data))
    target = torch.stack([d["targets"][TRAIN] for d in data])
    assert w.shape == (8, 116)
    order = pd.read_csv(
        FIT / "travel_time.csv", dtype={"gauge": str}, float_precision="round_trip"
    ).set_index("gauge")
    kernels = order.loc[list(PILOT), [f"lag_{i}" for i in range(fit.TAPS)]].to_numpy()
    assert np.allclose(kernels.sum(1), 1)
    return x, attrs, w, target, kernels


def start_model(count):
    if count == 0:
        m = frozen(1)
        # Keep full 41-station normalization and the production initial weights.
        torch.manual_seed(SEED)
        return OWPLSTM(m.input_mean, m.input_std, m.output_mean, m.output_std)
    return frozen({72: 1, 144: 2}[count]).requires_grad_(True)


def snapshots(count, x, a, weights, y, kernels, out):
    """Record a few Adam states along a single 144-update trajectory."""
    torch.manual_seed(SEED)
    model = start_model(count)
    windows = tr._training_windows(TRAIN)
    initial = model.state_dict()
    active = sum(
        y[:, w.start - WARM : w.stop - WARM].isfinite().any().item() for w in windows
    )
    assert active == len(windows) == 144
    assert all(
        y[:, windows[i].start - WARM : windows[i].stop - WARM].isfinite().any(1).sum()
        >= 6
        for i in SAMPLES
    )
    if count != 144:
        kernels = None
    adam = torch.optim.Adam
    prior = count if count < 144 else 0
    order = torch.Generator().manual_seed(SEED + 701)
    for _ in range(prior):
        torch.randperm(len(windows), generator=order)
    checkpoint = {
        "pass": prior,
        "order": order.get_state(),
        "optimizer": adam(model.parameters()).state_dict(),
    }
    torch.save(initial, out / "000.pt")
    steps = 0

    def collect(opt, args, kwargs):
        nonlocal steps
        steps += 1
        if steps in CHECKS:
            torch.save(model.state_dict(), out / f"{steps:03d}.pt")
            print(
                "snapshot",
                count,
                steps,
                time.strftime("%H:%M:%S", time.gmtime()),
                flush=True,
            )

    def monitored(*args, **kwargs):
        opt = adam(*args, **kwargs)
        opt.register_step_post_hook(collect)
        return opt

    class Complete(Exception):
        pass

    def stop(row, opt, order):
        row["prior"] = count
        pd.DataFrame([row]).to_csv(out / "steps.csv", index=False)
        print(row, flush=True)
        raise Complete

    with patch.object(torch.optim, "Adam", monitored):
        try:
            fit._fit_arrays(
                model,
                TRAIN,
                SEED,
                x,
                a,
                weights,
                y,
                kernels,
                checkpoint=checkpoint,
                on_pass=stop,
            )
        except Complete:
            assert steps == len(windows)
            return
    raise RuntimeError("Expected a single pass")


def objective(model, state, cut, x, a, w, y, taps, scale, counts):
    """Deterministic derivatives under fixed parameters. Dropout remains off."""
    label = y[:, cut.start - WARM : cut.stop - WARM]
    if taps is None:
        depth, _ = model.signed_runoff(x[:, cut], a, state)
        p = w @ depth.double()
    else:
        depth, _ = model(x[:, cut.start - fit.CONTEXT : cut.stop], a, state)
        p = fit._filtered_depth(depth, w, taps)
    loss = 144 * loss_contribution(p, label, scale, counts)
    g = torch.cat(
        [v.reshape(-1) for v in torch.autograd.grad(loss, model.parameters())]
    ).double()
    return p.detach(), g.detach(), float(loss.detach())


@torch.no_grad()
def roll(model, states, chunks, x, a, i, n):
    state = states[i - n]
    for cut in chunks[i - n : i]:
        _, state = model.signed_runoff(x[:, cut], a, state)
    return state


def compare(count, x, a, w, y, kernels, out):
    start = time.monotonic()
    model = start_model(count).eval()
    windows = tr._training_windows(TRAIN)
    counts = y.isfinite().sum(1, keepdims=True)
    sd = torch.stack([v[v.isfinite()].std(unbiased=False) for v in y])
    if count == 144:
        starts = [slice(s.start - fit.CONTEXT, s.stop - fit.CONTEXT) for s in windows]
        taps = torch.as_tensor(kernels, dtype=torch.double)
        scale = sd[:, None] + 0.01
    else:
        starts = windows
        taps = None
        scale = model.output_std
    old = fit._initial_states(model, x, a, starts)
    before = torch.cat([v.detach().flatten() for v in model.parameters()]).double()
    for n in CHECKS:
        path = out / f"metrics_{n:03d}.csv"
        if path.exists():
            continue
        model.load_state_dict(
            torch.load(out / f"{n:03d}.pt", map_location="cpu", weights_only=True)
        )
        fresh = fit._initial_states(model, x, a, starts)
        current = torch.cat([v.detach().flatten() for v in model.parameters()]).double()
        drift = float((current - before).norm() / before.norm())
        rows = []
        for index in SAMPLES:
            cut = windows[index]
            ref = fresh[index]
            p, g, loss = objective(model, ref, cut, x, a, w, y, taps, scale, counts)
            zero = tuple(torch.zeros_like(v) for v in ref)
            for mode, hist in (
                ("reset", zero),
                ("cached", old[index]),
                ("one", roll(model, old, starts, x, a, index, 1)),
                ("four", roll(model, old, starts, x, a, index, 4)),
            ):
                q, h, other = objective(
                    model, hist, cut, x, a, w, y, taps, scale, counts
                )
                if n == 0 and mode != "reset":
                    torch.testing.assert_close(q, p, rtol=0, atol=0)
                    torch.testing.assert_close(g, h, rtol=0, atol=0)
                rms = (q - p).square().mean(dim=1).sqrt() / sd
                rows.append(
                    {
                        "prior": count,
                        "updates": n,
                        "window": index,
                        "mode": mode,
                        "relative_parameter_change": drift,
                        "h_rms": float((ref[0] - hist[0]).square().mean().sqrt()),
                        "c_rms": float((ref[1] - hist[1]).square().mean().sqrt()),
                        "full_loss": loss,
                        "mode_loss": other,
                        "full_norm": float(g.norm()),
                        "mode_norm": float(h.norm()),
                        "cosine": float(
                            torch.nn.functional.cosine_similarity(g, h, dim=0)
                        ),
                        "relative_error": float((g - h).norm() / g.norm()),
                        **{gauge: float(v) for gauge, v in zip(PILOT, rms)},
                    }
                )
        frame = pd.DataFrame(rows)
        assert np.all(np.isfinite(frame.drop(columns="mode").to_numpy()))
        frame.to_csv(path, index=False)
        print(
            "completed",
            count,
            n,
            round(time.monotonic() - start, 1),
            frame.groupby("mode").cosine.median().round(5).to_dict(),
            flush=True,
        )


def summarize():
    trials = CACHE / "drift"
    steps = pd.concat(
        [pd.read_csv(path) for path in sorted(trials.glob("*/steps.csv"))],
        ignore_index=True,
    )
    frames = pd.concat(
        [pd.read_csv(path) for path in sorted(trials.glob("*/metrics_*.csv"))],
        ignore_index=True,
    )
    frames = frames.sort_values(["prior", "updates", "window", "mode"])
    frames["median_depth_change_sd"] = frames[list(PILOT)].median(axis=1)
    table = (
        frames.groupby(["prior", "updates", "mode"])
        .agg(
            windows=("window", "nunique"),
            parameter_change=("relative_parameter_change", "first"),
            median_cosine=("cosine", "median"),
            minimum_cosine=("cosine", "min"),
            median_relative_error=("relative_error", "median"),
            median_change_sd=("median_depth_change_sd", "median"),
        )
        .reset_index()
    )
    for key, frame in (("steps", steps), ("audit", frames), ("summary", table)):
        frame.to_csv(HERE / f"boundary_{key}.csv", index=False, float_format="%.10g")
    print(table[table["mode"] == "cached"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior", type=int, choices=[0, 72, 144], nargs="+", default=[72, 144, 0]
    )
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize()
    else:
        inputs = prepare()
        for prior in args.prior:
            d = CACHE / "drift" / str(prior)
            d.mkdir(exist_ok=True, parents=True)
            if not (d / "steps.csv").exists():
                snapshots(prior, *inputs, d)
            compare(prior, *inputs, d)
