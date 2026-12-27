"""Disentangle hydrograph phase, bias, spread and missed shape across checkpoints.

Lag corrections are diagnostics, including advances that would use future
runoff. None of the corrected series are forecasts or used in selection.
"""

import argparse

import numpy as np
import pandas as pd
from diagnose import CHECKS, HERE, PERIODS, SCRATCH, correlation, lag

BOUND = 96


def decompose(obs, sim):
    sigma = obs.std()
    z = sim.std() / sigma
    b = ((sim.mean() - obs.mean()) / sigma) ** 2
    spread = (z - 1) ** 2
    shape = 2 * z * (1 - correlation(obs, sim)) if z else 0.0
    skill = 1 - ((sim - obs) ** 2).mean() / sigma**2
    np.testing.assert_allclose(1 - skill, b + spread + shape, rtol=1e-9, atol=1e-9)
    return {
        "nse": skill,
        "mean_penalty": b,
        "spread_penalty": spread,
        "shape_penalty": shape,
    }


def matched_indices(y):
    # Fix the observation sample independent of the chosen simulation shift.
    i = BOUND + np.flatnonzero(np.isfinite(y[BOUND:-BOUND]))
    if not len(i) or not y[i].std() > 0:
        raise ValueError("No variable interior observations")
    return i


def evaluate(y, q, frozen):
    i = matched_indices(y)
    base = decompose(y[i], q[i])
    this = lag(y, q, BOUND)[0]
    if not np.isfinite(frozen):
        return {
            **base,
            "fit_shift": np.nan,
            "shift": this,
            "aligned": np.nan,
            "improvement": np.nan,
        }
    after = decompose(y[i], q[i + int(frozen)])
    return {
        **base,
        "fit_shift": frozen,
        "shift": this,
        "aligned": after["nse"],
        "improvement": after["nse"] - base["nse"],
        "gain_in_correlation": correlation(y[i], q[i + int(frozen)])
        - correlation(y[i], q[i]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    rows = []
    for epoch, n in CHECKS.items():
        parent = SCRATCH / f"e{epoch}"
        for f in sorted(parent.glob("*_reference.npz")):
            g = f.name.split("_")[0]
            if args.partial and not (parent / f"{g}.npz").is_file():
                continue
            with np.load(f) as d, np.load(parent / f"{g}.npz") as r:
                assert d["digest"] == r["digest"] and d["signature"] == r["signature"]
                y = d["observed"]
                direct = d["direct"]
                out = r["q"]
            for name, q in [("direct", direct), ("routed", out)]:
                fit = PERIODS["fit"]
                estimated = lag(y[fit], q[fit], BOUND)[0]
                for role, cut in PERIODS.items():
                    rows.append(
                        {
                            "gauge": g,
                            "pass_count": n,
                            "mode": name,
                            "period": role,
                            "hydraulic_shift_h": lag(direct[cut], out[cut], BOUND)[0],
                            **evaluate(y[cut], q[cut], estimated),
                        }
                    )
    df = pd.DataFrame(rows)
    if not args.partial:
        assert len(df) == 492
    table = df.groupby(["period", "pass_count", "mode"]).agg(
        gauges=("gauge", "nunique"),
        lag=("shift", "median"),
        hydraulic=("hydraulic_shift_h", "median"),
        saturated=("shift", lambda x: (abs(x) == BOUND).sum()),
        nse=("nse", "median"),
        nse_after_shift=("aligned", "median"),
        delta=("improvement", "median"),
        improved=("improvement", lambda x: (x > 1e-8).sum()),
        mean=("mean_penalty", "median"),
        spread=("spread_penalty", "median"),
        shape=("shape_penalty", "median"),
    )
    print(table.round(4).to_string())
    folder = SCRATCH if args.partial else HERE
    df.to_csv(folder / "phase.csv", index=False, float_format="%.10g")
    table.to_csv(folder / "phase_summary.csv", float_format="%.10g")


if __name__ == "__main__":
    main()
