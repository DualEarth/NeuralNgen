"""Describe full-record gauge weights without evaluating a candidate model.

Read archived source-only labels on the extended fitting clock. An offset
stabilizes low variance records and changes each watershed's NSE multiplier.
Equal averaging over gauges and normalization by paired hours both apply.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import OUT, PLAN

HERE = Path(__file__).resolve().parent


def records(g):
    with np.load(OUT / f"history/{g}.npz") as d:
        assert d["gauge"] == g
        y = d["observed"][int(d["fit"]) : int(d["validation"])]
    with np.load(OUT / f"e3/{g}_local.npz") as d:
        assert d["gauge"] == g
        a = float(d["area"])
        w = d["weights"]
        assert np.isclose(w.sum(), 1.0)
    x = y[np.isfinite(y)] * 3.6 / a
    mu, sigma = x.mean(), x.std()
    assert mu > 0 and sigma > 0
    record = {
        "gauge": g,
        "paired": len(x),
        "divides": len(w),
        "mean_mm_h": mu,
        "sigma_mm_h": sigma,
        "min_area_fraction": min(w),
        "max_area_fraction": max(w),
        "effective_area_count": 1.0 / (w @ w),
    }
    for h in (0.0, 0.01, 0.05, 0.1):
        name = f"{h:.2f}".replace(".", "_")
        record[f"nse_penalty_{name}"] = (sigma / (sigma + h)) ** 2
        record[f"bias_penalty_{name}"] = (0.25 * mu / (sigma + h)) ** 2
    return record


def main():
    plan = json.loads(PLAN.read_text())
    assert not plan["train"].keys() & plan["holdout"].keys()
    rows = pd.DataFrame([records(g) for g in plan["train"]])
    assert len(rows) == 41 and rows.paired.sum() == 3291584
    rows.to_csv(HERE / "scales.csv", index=False, float_format="%.12g")
    cols = rows.filter(regex="penalty")
    df = cols.describe().T
    df["spread"] = df["max"] / df["min"]
    df["min_location"] = [rows.loc[cols[c].idxmin(), "gauge"] for c in cols]
    df["max_location"] = [rows.loc[cols[c].idxmax(), "gauge"] for c in cols]
    print(df.to_string())
    print(
        rows[["min_area_fraction", "max_area_fraction", "effective_area_count"]]
        .describe()
        .T
    )


if __name__ == "__main__":
    main()
