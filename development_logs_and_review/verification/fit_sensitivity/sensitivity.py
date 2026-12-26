"""CPU perturbations of frozen direct runoff during the training interval."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FIT = ROOT / "runs/fit_dynamics"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from verify_training_response import HOURS, SPIN, panel

from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.owp import OWPLSTM

WEEK = 168
SCALERS = ("input_mean", "input_std", "output_mean", "output_std")


def mean_field(field, studies):
    """Use each unique area once, including on the nested Carmel network."""
    output = torch.empty_like(field)
    start = 0
    for s in studies:
        weights = field.new_tensor(s.domain.network.area_km2)
        block = slice(start, start + len(weights))
        weights /= weights.sum()
        centered = field[block] - field[start]
        output[block] = field[start] + torch.tensordot(weights, centered, dims=1)
        start = block.stop
    return output


def probes(name, studies):
    x = torch.cat([s.domain.forcing[:, : SPIN + HOURS] for s in studies])
    a = torch.cat([s.domain.attributes for s in studies])
    yield "continuous", x, a
    for k, label in enumerate(("delay_precip", "delay_temp")):
        delayed = x.clone()
        delayed[:, SPIN:, k] = x[:, SPIN - WEEK : -WEEK, k]
        yield label, delayed, a
    weather = mean_field(x, studies)
    if name == "mixed":
        torch.testing.assert_close(weather, x, rtol=0, atol=0)
    yield "mean_weather", weather, a
    yield "mean_terrain", x, mean_field(a, studies)
    yield "weekly_reset", x, a


def predict(model, x, a, weights, reset):
    state = None
    for t in range(0, SPIN, WEEK):
        _, state = model(x[:, t : min(t + WEEK, SPIN)], a, state)
    values = []
    for t in range(SPIN, SPIN + HOURS, WEEK):
        if reset and t > SPIN:
            state = None
        depth, state = model(x[:, t : t + WEEK], a, state)
        values.append(depth.double())
    pred = weights @ torch.cat(values, dim=1)
    if not torch.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Invalid direct runoff")
    return pred.numpy()


def score(y, q, base, ids):
    ok = np.isfinite(y)
    obs = np.where(ok, y, 0)
    tss = np.nansum((y - np.nanmean(y, axis=1, keepdims=True)) ** 2, axis=1)
    if (tss <= 0).any() or (obs.sum(axis=1) <= 0).any():
        raise ValueError("Scoring requires varying observations and positive volume")
    err = np.where(ok, q - y, 0)
    nse = 1 - (err**2).sum(axis=1) / tss
    bias = 100 * err.sum(axis=1) / obs.sum(axis=1)
    response = np.sqrt(np.where(ok, (q - base) ** 2, 0).sum(axis=1) / tss)
    return pd.DataFrame(
        {
            "gauge": ids,
            "hours": ok.sum(axis=1),
            "nse": nse,
            "bias_pct": bias,
            "abs_bias_pct": abs(bias),
            "passed": (nse >= 0.5) & (abs(bias) <= 25),
            "response_sd": response,
        }
    )


@torch.no_grad()
def run(name):
    studies, ids = panel(Path("/data/ngen"), name)
    weights = upstream_weights(studies)
    y = torch.cat([s.observed_depth()[:, s.train] for s in studies]).numpy()
    v9 = FIT / "routed" / f"{name}-1-0-101-v9"
    local = FIT / "local" / f"{name}-1-0-101-shuffled72"
    inputs = list(probes(name, studies))
    scalers = {}
    cases = [
        (v9 / "check_003.pt", 3, "local_", "separate"),
        (local / "072.pt", 72, "", "separate"),
    ]
    for seed, tag, epoch in (
        (101, "both_v9", 3),
        (101, "both_twice_delay", 0),
        (902, "both_twice_delay", 0),
    ):
        trial = FIT / "routed" / f"{name}-1-0-{seed}-{tag}"
        cases.append((trial / f"check_{epoch:03d}.pt", epoch, "local_", "joint"))
    for path, epoch, prefix, calibration in cases:
        if prefix:
            with np.load(
                path.parent / f"replay_{epoch:03d}.npz", allow_pickle=False
            ) as archive:
                np.testing.assert_array_equal(y, archive["y"])
                saved = archive["a"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        moments = tuple(state[k] for k in SCALERS)
        if calibration in scalers:
            torch.testing.assert_close(moments, scalers[calibration], rtol=0, atol=0)
        scalers[calibration] = moments
        model = OWPLSTM(*moments).eval()
        model.load_state_dict(state)
        scores = pd.read_csv(path.parent / "scores.csv", dtype={"gauge": str})
        ref = scores[scores.epoch == epoch]
        np.testing.assert_array_equal(ref.gauge, ids)
        tag = ref.tag.iloc[0]
        for label, x, a in inputs:
            q = predict(model, x, a, weights, label == "weekly_reset")
            if label == "continuous":
                base = q
            f = score(y, q, base, ids)
            if label == "continuous":
                base_nse = f.nse
                np.testing.assert_array_equal(f.hours, ref.hours)
                dn = np.max(abs(f.nse.to_numpy() - ref[prefix + "nse"].to_numpy()))
                db = np.max(
                    abs(f.bias_pct.to_numpy() - ref[prefix + "bias"].to_numpy())
                )
                print(name, tag, "maximum differences from archive", dn, db, flush=True)
                if prefix:
                    np.testing.assert_allclose(q, saved, atol=1e-5, rtol=1e-5)
                if dn > 1e-4 or db > 0.01:
                    raise ValueError("Control disagrees with original replay")
            if label == "weekly_reset":
                np.testing.assert_array_equal(q[:, :WEEK], base[:, :WEEK])
            print(name, tag, label, round(f.nse.median(), 4), flush=True)
            yield f.assign(
                panel=name,
                model=tag,
                seed=int(ref.seed.iloc[0]),
                epoch=epoch,
                probe=label,
                nse_change=f.nse - base_nse,
            )


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    frames = [frame for name in ("mixed", "coast") for frame in run(name)]
    gauges = pd.concat(frames, ignore_index=True)
    keys = ["panel", "model", "seed", "epoch", "probe"]
    summary = gauges.groupby(keys, sort=False, as_index=False).agg(
        median_nse=("nse", "median"),
        median_nse_change=("nse_change", "median"),
        median_abs_bias_pct=("abs_bias_pct", "median"),
        passes=("passed", "sum"),
        median_response_sd=("response_sd", "median"),
    )
    gauges.to_csv(OUT / "gauges.csv", index=False, float_format="%.10g")
    summary.to_csv(OUT / "panels.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
