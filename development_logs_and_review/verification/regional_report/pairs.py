"""Describe paired results without counting a repeated seed as a new gauge.

The comparison across both panels uses their one common prespecified seed.
Hydrologic regions are resampled as clusters. These experiments share a year
and training decisions. Ranges therefore measure composition sensitivity only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE.parent / "regional_trials"
I = HERE.parent / "regional_inputs"


def pairs():
    all_rows = pd.concat(
        pd.read_csv(T / f"budget_{panel}_gauges.csv", dtype={"gauge": str})
        for panel in ("pilot", "confirm")
    )
    df = all_rows[
        (all_rows.seed == 101) & (all_rows.period != "fit") & (all_rows["mode"] == "sv")
    ]
    assert df.continuous_channel.all() and len(df) == 66 and df.gauge.nunique() == 33
    ix = ["panel", "period", "gauge"]
    a, b = (
        df[df.clock == clock].set_index(ix).sort_index()
        for clock in ("short", "decade")
    )
    assert a.index.is_unique and a.index.equals(b.index)
    for field in ("valid", "mean_obs", "max_obs"):
        np.testing.assert_array_equal(a[field], b[field])
    cols = ["nse", "bias_pct", "passed", "lag_h"]
    p = a[cols].add_suffix("_short").join(b[cols].add_suffix("_decade")).reset_index()
    p["nse_change"] = p.nse_decade - p.nse_short
    p["abs_bias_change"] = p.bias_pct_decade.abs() - p.bias_pct_short.abs()
    p["qualified_change"] = p.passed_decade - p.passed_short
    labels = pd.read_csv(
        I / "selection_by_station.csv", dtype={"gauge": str, "huc_02": str}
    )
    p = p.merge(
        labels[["gauge", "huc_02", "gauge_name"]],
        on="gauge",
        how="left",
        validate="one_to_one",
    )
    assert p.notna().all().all()
    return p


def composition(x, rng):
    groups = x.groupby("huc_02", sort=True)
    n = len(groups)
    # Resample entire regions with all their paired watershed results. Repeat
    # watershed rows when the region is drawn multiple times.
    idx = list(groups.indices.values())
    draws = rng.integers(0, n, (20000, n))
    v = x[["qualified_change", "nse_change", "abs_bias_change"]].to_numpy()
    samples = np.empty((len(draws), 3))
    for k, row in enumerate(draws):
        data = v[np.concatenate([idx[i] for i in row])]
        samples[k, 0] = data[:, 0].mean()
        samples[k, 1:] = np.median(data[:, 1:], axis=0)
    q = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "gauges": len(x),
        "regions": n,
        "old_joint": x.passed_short.sum(),
        "new_joint": x.passed_decade.sum(),
        "joint_gain": x.qualified_change.mean(),
        "joint_lower": q[0, 0],
        "joint_upper": q[1, 0],
        "nse_better": (x.nse_change > 0).sum(),
        "nse_change": x.nse_change.median(),
        "nse_lower": q[0, 1],
        "nse_upper": q[1, 1],
        "bias_better": (x.abs_bias_change < 0).sum(),
        "abias_change": x.abs_bias_change.median(),
        "abias_lower": q[0, 2],
        "abias_upper": q[1, 2],
        "median_nse_short": x.nse_short.median(),
        "median_nse_decade": x.nse_decade.median(),
        "median_abias_short": x.bias_pct_short.abs().median(),
        "median_abias_decade": x.bias_pct_decade.abs().median(),
    }


def main():
    d = pairs()
    d.to_csv(HERE / "endpoints.csv", index=False, float_format="%.10g")
    rng = np.random.default_rng(20261227)
    out = pd.DataFrame(
        [
            {"period": k, **composition(x, rng)}
            for k, x in d.groupby("period", sort=True)
        ]
    )
    out.to_csv(HERE / "composition.csv", index=False, float_format="%.10g")
    print(out.set_index("period").T.round(4))


if __name__ == "__main__":
    main()
