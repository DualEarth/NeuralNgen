"""Decompose squared outlet error across three independent fits.

Each comparison uses three frozen histories for the same basin and dates.
A separate nonlinear replay tests the effect of averaging local depths before
routing. This diagnostic neither chooses a seed nor produces deployment weights.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hindcast import RECORD, YEARS, cut
from hydraulic_score import ROOT, solve
from independent import restore
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log
from serial_channel import kernel

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

SEEDS = (101, 211, 353)


def fields(year, history, gauge, seed, study):
    if year == 2008:
        stem = f"{history}_{seed}"
        folder = RECORD / stem
        file = folder / f"local_{gauge}.npz"
        model = restore(RECORD / f"{stem}.pt")
        var, ids = "depth", "divide"
    else:
        n = 14 if history == "decade" else 51
        stem = f"pilot_{history}_carried_{seed}_{n}"
        folder = ROOT / f"{stem}_{n}"
        file = OUT / stem / f"external{n}/{gauge}.npz"
        model = restore(OUT / stem / f"pass{n}.pt")
        var, ids = "local", "divides"
    net = study.domain.network
    with np.load(file) as f:
        np.testing.assert_array_equal(f[ids], net.divide_ids)
        assert (
            str(f["digest"]) == model.digest().hex()
            and str(f["start"]) == study.domain.times[0].isoformat()
        )
        x = f[var]
    assert (folder / f"{gauge}_0.npz").exists() and x.shape == (
        len(net),
        study.validation.stop,
    )
    q, _ = solve(net, x, TRAINING_CFL_FACTOR, 0, folder, gauge)
    return x, q


def terms(y, q, p):
    observed = np.isfinite(y)
    mid = q.mean(0)
    total = np.mean((q[:, observed] - y[observed]) ** 2)
    common = np.mean((mid[observed] - y[observed]) ** 2)
    spread = np.mean((q[:, observed] - mid[observed]) ** 2)
    np.testing.assert_allclose(total, common + spread, atol=1e-13, rtol=1e-12)
    results = [score(y, x) for x in q]
    b, a = score(y, mid), score(y, p)
    bias = np.array([row["bias_pct"] for row in results])
    return {
        "hours": observed.sum(),
        "mean_squared_error": total,
        "common_mse": common,
        "spread_mse": spread,
        "spread_pct": 100 * spread / total,
        "same_bias_sign": int(bias.min() * bias.max() > 0),
        "qualified_seeds": sum(row["passed"] for row in results),
        "median_nse": np.median([row["nse"] for row in results]),
        "median_abs_bias_pct": np.median(abs(bias)),
        **{f"nse_{seed}": row["nse"] for seed, row in zip(SEEDS, results, strict=True)},
        "mean_flow_nse": b["nse"],
        "mean_flow_bias": b["bias_pct"],
        "mean_flow_passed": b["passed"],
        "mean_runoff_nse": a["nse"],
        "mean_runoff_bias": a["bias_pct"],
        "mean_runoff_passed": a["passed"],
        "router_difference_pct": 100 * np.abs(p - mid).sum() / mid.sum()
        if mid.sum() > 0
        else np.nan,
    }


def check(job):
    year, history, g = job
    source = g in PANELS["pilot"][0]
    d = json.loads(PLAN.read_text())["train"][g]
    s, _ = panel_case(
        d, g, "decade" if year == 2008 or (source and history == "decade") else "short"
    )
    if year == 2008:
        s = cut(s, history, source)
    local, q = zip(*(fields(year, history, g, seed, s) for seed in SEEDS))
    path = OUT / "seeds" / f"{year}_{history}"
    forecast, audit = solve(
        s.domain.network,
        np.mean(local, axis=0, dtype=float),
        TRAINING_CFL_FACTOR,
        0,
        path,
        g,
    )
    log("routed", year, history, g, round(audit["seconds"], 1))
    rows = []
    for wy in YEARS if year == 2008 else [2012]:
        clock = s.domain.times[: len(forecast)]
        k = (clock >= f"{wy - 1}-10-01") & (clock < f"{wy}-10-01")
        assert (
            k.sum() == (8784 if wy == 2012 else 8760)
            and k.argmax() >= s.validation.start
        )
        y = s.observed[0, : len(forecast)].numpy()[k]
        rows.append(
            {
                "fit_end": year,
                "history": history,
                "role": "future" if source else "probe",
                "gauge": g,
                "year": wy,
                **terms(y, np.array(q)[:, k], forecast[k]),
            }
        )
    return rows


def main():
    torch.set_num_threads(1)
    kernel()
    cases = [(2008, "short"), (2008, "extended"), (2011, "short"), (2011, "decade")]
    jobs = [(end, h, g) for end, h in cases for g in sum(PANELS["pilot"], ())]
    with ProcessPoolExecutor(max_workers=3) as pool:
        df = pd.DataFrame(chain.from_iterable(pool.map(check, jobs)))
    assert len(df) == 120
    earlier = pd.read_csv(HERE / "hindcast_sv.csv", dtype={"gauge": str})
    end = pd.read_csv(HERE / "budget_pilot_gauges.csv", dtype={"gauge": str})
    end = (
        end[(end.period != "fit") & (end["mode"] == "sv")]
        .rename(columns={"clock": "history"})
        .assign(year=2012)
    )
    for year, raw in [(2008, earlier), (2011, end)]:
        index = ["history", "gauge", "year"]
        expected = raw.pivot(index=index, columns="seed", values="nse").sort_index()
        actual = df[df.fit_end == year].set_index(index).sort_index()
        assert actual.index.equals(expected.index)
        np.testing.assert_allclose(
            actual[[f"nse_{s}" for s in SEEDS]],
            expected[list(SEEDS)],
            rtol=1e-8,
            atol=1e-9,
        )
    df.to_csv(HERE / "seed_error.csv", index=False, float_format="%.10g")
    t = df.groupby(["fit_end", "history", "role"]).agg(
        cases=("gauge", "size"),
        spread_pct=("spread_pct", "median"),
        same_bias=("same_bias_sign", "sum"),
        single_passes=("qualified_seeds", "sum"),
        q_passes=("mean_flow_passed", "sum"),
        r_passes=("mean_runoff_passed", "sum"),
        median_single=("median_nse", "median"),
        mean_runoff=("mean_runoff_nse", "median"),
        channel_diff=("router_difference_pct", "median"),
    )
    t.to_csv(HERE / "seed_summary.csv", float_format="%.10g")
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
