"""Does the outlet distinguish the learned arrangement of local hydrographs?

Fix every basin-hour runoff volume and use the full nonlinear channel. In one
control all divides receive the same depth. In a second, order paths by their
middle-rate travel time and reflect their cumulative area coordinate. Split
unequal-area source divides in proportion to overlap at the receiving divide.
Never shift storm time, change the local volumes before redistribution, or
read spatial holdouts. Use the prespecified 14-pass endpoint for each pair.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import ROOT, solve
from independent import restore
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log
from serial_channel import kernel

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def reflect(w, lag):
    """Return the receiving-by-donor depth mixing matrix."""
    order = np.argsort(lag, kind="stable")
    bounds = np.r_[0.0, np.cumsum(w[order])]
    np.testing.assert_allclose(bounds[-1], 1.0, atol=1e-13, rtol=0)
    lo, hi = bounds[:-1], bounds[1:]
    left = np.maximum(lo[:, None], 1.0 - hi)
    right = np.minimum(hi[:, None], 1.0 - lo)
    share = np.empty_like(left)
    share[np.ix_(order, order)] = np.maximum(0.0, right - left)
    np.testing.assert_allclose(share, share.T, atol=2e-15, rtol=0)
    mat = share / w[:, None]
    np.testing.assert_allclose(w @ mat, w, atol=1.0e-13, rtol=0)
    np.testing.assert_allclose(mat.sum(1), 1.0, atol=1.0e-9, rtol=0)
    return mat


def check():
    np.testing.assert_allclose(reflect(np.array([1.0]), np.array([2.0])), [[1.0]])
    np.testing.assert_allclose(
        reflect(np.ones(3) / 3, np.array([1.0, 0.0, 2.0])),
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        reflect(np.array([0.2, 0.3, 0.5]), np.arange(3.0)),
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.4, 0.6, 0.0]],
        atol=1e-14,
    )


def compare(job):
    panel, seed, g = job
    name = f"{panel}_decade_carried_{seed}_14"
    fit = g in PANELS[panel][0]
    s, paths = panel_case(
        json.loads(PLAN.read_text())["train"][g], g, "decade" if fit else "short"
    )
    net = s.domain.network
    with np.load(OUT / name / f"external14/{g}.npz") as f:
        assert str(f["digest"]) == restore(OUT / name / "pass14.pt").digest().hex()
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        assert f["split"] == s.validation.start
        assert f["start"] == s.domain.times[0].isoformat()
        depths = f["local"]
        assert depths.shape == (len(net), s.validation.stop)
    baseline = ROOT / f"{name}_14"
    assert (baseline / f"{g}_0.npz").exists()
    q, _ = solve(net, depths, TRAINING_CFL_FACTOR, 0, baseline, g)
    x = depths.astype(float)
    area = np.array(net.area_km2)
    w = area / area.sum()
    lag = paths.numpy()[1] @ np.arange(paths.shape[-1])
    swap = reflect(w, lag)
    pooled = w @ x
    periods = {"future" if fit else "probe": s.validation}
    if fit:
        periods["fit"] = s.train
    rows = []
    for mode in ["uniform", "reflected"]:
        z = np.broadcast_to(pooled, x.shape) if mode == "uniform" else swap @ x
        assert np.min(z) >= 0
        np.testing.assert_allclose(w @ z, pooled, rtol=1e-12, atol=1e-12)
        folder = OUT / "placement" / name / mode
        p, audit = solve(net, z, TRAINING_CFL_FACTOR, 0, folder, g)
        for period, cut in periods.items():
            obs = s.observed[0, cut].numpy()
            a, b = score(obs, q[cut]), score(obs, p[cut])
            l1 = w @ np.abs(x[:, cut] - z[:, cut]).sum(1)
            delta = np.abs(p[cut] - q[cut]).sum()
            rows.append(
                {
                    "panel": panel,
                    "seed": seed,
                    "gauge": g,
                    "divides": len(w),
                    "period": period,
                    "mode": mode,
                    "max_balance_m3": audit["max_balance_m3"],
                    "nse": a["nse"],
                    "nse_control": b["nse"],
                    "learned_gain": a["nse"] - b["nse"],
                    "bias_pct": a["bias_pct"],
                    "control_bias_pct": b["bias_pct"],
                    "passed": a["passed"],
                    "passed_control": b["passed"],
                    "lag_sd_h": np.sqrt(w @ (lag - w @ lag) ** 2),
                    "local_diff_pct": 100 * l1 / pooled[cut].sum(),
                    "outlet_diff_pct": 100 * delta / q[cut].sum(),
                    "transmission_pct": 100 * delta * 3.6 / (l1 * area.sum())
                    if l1 > 1.0e-8
                    else np.nan,
                }
            )
        log(name, g, mode, round(audit["seconds"], 1), "s")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=tuple(PANELS))
    parser.add_argument("--workers", type=int, default=2)
    opts = parser.parse_args()
    check()
    torch.set_num_threads(1)
    kernel()
    source, probes = PANELS[opts.panel]
    seeds = (101, 211, 353) if opts.panel == "pilot" else (101,)
    jobs = [(opts.panel, seed, g) for seed in seeds for g in source + probes]
    with ProcessPoolExecutor(max_workers=opts.workers) as workers:
        records = list(chain.from_iterable(workers.map(compare, jobs)))
    df = pd.DataFrame(records)
    reference = pd.read_csv(
        HERE / f"budget_{opts.panel}_gauges.csv", dtype={"gauge": str}
    )
    ref = reference[(reference.clock == "decade") & (reference["mode"] == "sv")]
    key = ["gauge", "period", "seed"]
    for mode in ["uniform", "reflected"]:
        x = df[df["mode"] == mode].set_index(key).sort_index()
        y = ref.set_index(key).sort_index()
        assert x.index.equals(y.index)
        np.testing.assert_allclose(x.nse, y.nse, rtol=1.0e-8, atol=1.0e-9)
    df.to_csv(HERE / f"placement_{opts.panel}.csv", index=False, float_format="%.10g")
    print(
        df.groupby(["period", "mode"])
        .agg(
            n=("gauge", "size"),
            local=("local_diff_pct", "median"),
            outlet=("outlet_diff_pct", "median"),
            transmission=("transmission_pct", "median"),
            median_gain=("learned_gain", "median"),
            better=("learned_gain", lambda x: (x > 1e-6).sum()),
            strong=("learned_gain", lambda x: (x > 0.01).sum()),
            worse=("learned_gain", lambda x: (x < -0.01).sum()),
            orig=("passed", "sum"),
            ctrl=("passed_control", "sum"),
        )
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
