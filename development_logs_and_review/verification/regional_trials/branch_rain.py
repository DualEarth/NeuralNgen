"""Assess whether the two nested CAMELS products can be simultaneous area means."""

import numpy as np
import pandas as pd
from diagnose import PERIODS
from nested import DOWN, UP, source
from owp_archive import _alternate
from panels import HERE


def consistency(whole, upper, f, bins, half_unit):
    # If the branch is nested and both series are true hourly area means,
    # whole = f * upper + (1 - f) * lower with nonnegative lower rainfall.
    assert whole.shape == upper.shape and np.isfinite([whole, upper]).all()
    assert min(whole.min(), upper.min()) >= 0 and 0 < f < 1

    def aggregate(x):
        return np.add.reduceat(x, np.arange(0, len(x), bins))

    remainder = whole - f * upper
    base = aggregate(whole)
    branch = aggregate(upper)
    upper_bound = aggregate(whole + half_unit)
    lower_bound = aggregate(np.maximum(upper - half_unit, 0))
    lost = np.maximum(f * branch - base, 0)
    lost_rounding = np.maximum(f * lower_bound - upper_bound, 0)
    return {
        "window_h": bins,
        "windows": len(base),
        "hours": len(whole),
        "whole_mm": base.sum(),
        "upper_mm": branch.sum(),
        "upper_area_frac": f,
        "upper_wet": int((branch > 0).sum()),
        "upper_wet_only": int(((base == 0) & (branch > 0)).sum()),
        "negative_remainder": int((lost > 1e-9).sum()),
        "largest_deficit_mm": float(lost.max()),
        "lost_upper_pct": 100 * lost.sum() / (f * branch.sum()),
        "robust_negative": int((lost_rounding > 1e-9).sum()),
        "lost_upper_min_pct": 100 * lost_rounding.sum() / (f * branch.sum()),
        "corr": np.corrcoef(base, branch)[0, 1],
        "min_hourly_lower_mm": remainder.min() / (1 - f),
    }


def main():
    s, _, weights, h, _ = source()
    fraction = float(weights[1, weights[0] > 0].sum())
    nc = h.data_dir / "hourly" / "usgs-streamflow-nldas_hourly.nc"
    aorc = (
        s.domain.forcing[0, : len(h.times), 0].numpy(),
        h.forcing(1)[0, :, 0].numpy(),
    )
    nldas = tuple(
        _alternate(nc, g, h.times).total_precipitation.to_numpy(float)
        for g in (DOWN, UP)
    )
    rows = []
    for label, pair in [("AORC", aorc), ("NLDAS", nldas)]:
        for phase, cut in PERIODS.items():
            assert h.times[cut][0].hour == 0
            for hours in [1, 6, 24, 168]:
                d = consistency(pair[0][cut], pair[1][cut], fraction, hours, 0.05)
                rows.append({"archive": label, "period": phase, **d})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "branch_rain.csv", index=False, float_format="%.10g")
    print(df[df.period == "validation"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
