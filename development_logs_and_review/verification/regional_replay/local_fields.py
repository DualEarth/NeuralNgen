"""Assess spatial dispersion and multi-year volumes where local labels are absent."""

import numpy as np
import pandas as pd
from diagnose import CHECKS, HERE, PERIODS, SCRATCH


def dispersion(depth, weights):
    """One for a uniform field, equal to the active area for a binary field."""
    mean = weights @ depth
    second = weights @ (depth**2)
    return np.divide(mean**2, second, out=np.full_like(mean, np.nan), where=second > 0)


def properties(data, cut):
    a = data["weights"]
    assert np.isclose(a.sum(), 1)
    x = data["local"][:, cut].astype(float)
    generated = a @ x
    precip = data["weather"][cut, 0].sum()
    raw = x.sum(1)
    total = a @ raw
    assert precip > 0
    q = generated >= np.quantile(generated, 0.99)
    peak = q & (generated > 0)
    # Area-normalized volume, and concentrated peaks in the same basin.
    return {
        "divides": len(a),
        "rain_mm": precip,
        "basin_runoff_mm": total,
        "ratio": total / precip,
        "fraction_area_above_rain": a @ (raw > precip),
        "above_rain": (raw > precip).sum(),
        "fraction_area_above_125pct_rain": a @ (raw > precip * 1.25),
        "above_125pct_rain": (raw > precip * 1.25).sum(),
        "inactive_divides": (raw == 0).sum(),
        "max_ratio": raw.max() / precip,
        "max_normalized_yield": raw.max() / total if total > 0 else np.nan,
        "max_volume_share": (a * raw).max() / total if total > 0 else np.nan,
        "active_area_equivalent": dispersion(raw[:, None], a)[0],
        "peak_area_equivalent": np.median(dispersion(x[:, peak], a))
        if peak.any()
        else np.nan,
        "zero_divide_fraction": (x == 0).mean(),
        "zero_area_fraction": a @ (x == 0).mean(1),
    }


def main():
    rows = []
    for epoch, count in CHECKS.items():
        files = sorted((SCRATCH / f"e{epoch}").glob("*_local.npz"))
        assert len(files) == 41
        for f in files:
            with np.load(f) as data:
                for key, cut in PERIODS.items():
                    rows.append(
                        dict(
                            gauge=data["gauge"].item(),
                            pass_count=count,
                            period=key,
                            **properties(data, cut),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "local_fields.csv", index=False, float_format="%.9g")
    summary = df.groupby(["period", "pass_count"]).agg(
        n=("divides", "sum"),
        above_rain=("above_rain", "sum"),
        above_125=("above_125pct_rain", "sum"),
        max_ratio=("max_ratio", "max"),
        inactive=("inactive_divides", "sum"),
        concentration=("active_area_equivalent", "median"),
        peak=("peak_area_equivalent", "median"),
        peak_below_half=("peak_area_equivalent", lambda s: (s < 0.5).sum()),
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
