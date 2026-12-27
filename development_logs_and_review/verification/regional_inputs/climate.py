"""Describe changes in the fit/validation records without using external gauges."""

import numpy as np
import pandas as pd
from check_selection import history
from source_data import CLOCK, PERIODS, series, table, write

SEASONS = {"OND": (10, 11, 12), "JFM": (1, 2, 3), "AMJ": (4, 5, 6), "JAS": (7, 8, 9)}


def matched(df):
    """Common valid month-day-hour slots over three complete water years."""
    ids = []
    for wy in (2010, 2011, 2012):
        year = (df.index.year + (df.index.month >= 10)) == wy
        leap = (df.index.month == 2) & (df.index.day == 29)
        ids.append(np.flatnonzero(year & ~leap))
    ids = np.stack(ids)
    assert ids.shape == (3, 8760)
    ok = np.all(np.isfinite(df.depth.to_numpy()[ids]), axis=0)
    return ids[:, ok]


def period_metrics(a):
    water = a.depth.dropna()
    valid = a.depth.notna()
    pp = a.p.loc[valid].sum()
    t = a.t - 273.15
    flow = water.to_numpy()
    mean = np.mean(flow) if len(flow) else np.nan
    var = np.var(flow) if len(flow) else np.nan
    highest = np.sort(flow)[::-1][: int(np.ceil(0.01 * len(flow)))]
    top_var = np.sum((highest - mean) ** 2) / (var * len(flow)) if var > 0 else np.nan
    return {
        "hours": len(a),
        "valid": len(water),
        "coverage": len(water) / len(a),
        "precip_mm_per_day": 24 * a.p.mean(),
        "precip_max_hour": a.p.max(),
        "precip_positive_pct": 100 * a.p.gt(0).mean(),
        "precip_positive_p95": a.p[a.p > 0].quantile(0.95),
        "cold_precip_pct": 100 * a.p[t <= 0].sum() / a.p.sum()
        if a.p.sum() > 0
        else np.nan,
        "temp_c": t.mean(),
        "subzero_pct": 100 * t.le(0).mean(),
        "precip_valid_mm_per_day": 24 * a.p[valid].mean(),
        "q_mm_per_day": 24 * mean,
        "q_std_mm_per_h": np.sqrt(var),
        "q_p99_mm_per_h": water.quantile(0.99),
        "q_peak_mm_per_h": water.max(),
        "q_top1_variance_pct": 100 * top_var,
        "q_zero_pct": 100 * water.eq(0).mean(),
        "q_over_p": water.sum() / pp if pp > 0 else np.nan,
        "valid_start": water.index.min(),
        "valid_end": water.index.max(),
    }


def records(gauge):
    df = series(gauge)
    assert df.index.equals(CLOCK)
    for key, (a, b) in PERIODS.items():
        z = df[(df.index >= a) & (df.index < b)]
        for season, months in {"all": range(1, 13), **SEASONS}.items():
            x = z[z.index.month.isin(months)]
            yield {"gauge": gauge, "period": key, "season": season, **period_metrics(x)}
    ids = matched(df)
    for i, wy in enumerate((2010, 2011, 2012)):
        yield {
            "gauge": gauge,
            "period": f"WY{wy}_matched",
            "season": "all",
            **period_metrics(df.iloc[ids[i]]),
        }
    for i, mask in [
        ("train_matched", ids[:2].flatten()),
        ("validation_matched", ids[2]),
    ]:
        yield {
            "gauge": gauge,
            "period": i,
            "season": "all",
            **period_metrics(df.iloc[mask]),
        }


def changes(climate):
    full = climate[climate.season == "all"].set_index(["period", "gauge"])
    result = []
    fit = history("train").set_index(["pass_count", "gauge"])
    val = history("validation").set_index(["pass_count", "gauge"])
    for count in (72, 144, 162):
        f, v = fit.loc[count], val.loc[count]
        q = pd.DataFrame(index=f.index)
        q["pass_count"] = count
        q["huc_02"] = f.huc_02
        for suff in ("", "_matched"):
            a = full.loc["train" + suff]
            b = full.loc["validation" + suff]
            q["hours_validation" + suff] = b.valid
            q["delta_temp_c" + suff] = b.temp_c - a.temp_c
            q["delta_cold_share_pt" + suff] = b.cold_precip_pct - a.cold_precip_pct
            for k, name in (
                ("precip_mm_per_day", "precip"),
                ("q_mm_per_day", "flow"),
                ("q_std_mm_per_h", "sd"),
                ("q_over_p", "runoff_ratio"),
                ("q_p99_mm_per_h", "q99"),
            ):
                q[name + "_ratio" + suff] = b[k] / a[k]
        q["fit_nse"] = f.nse
        q["validation_nse"] = v.nse
        q["fit_bias"] = f.volume_bias_pct
        q["validation_bias"] = v.volume_bias_pct
        q["delta_nse"] = v.nse - f.nse
        q["delta_bias"] = v.volume_bias_pct - f.volume_bias_pct
        q["delta_abs_bias"] = v.absolute_bias_pct - f.absolute_bias_pct
        q["nnse_gap"] = f.nnse - v.nnse
        q["rmse_ratio"] = v.rmse_m3s / f.rmse_m3s
        q["model_mean_ratio"] = (
            q.flow_ratio * (1 + v.volume_bias_pct / 100) / (1 + f.volume_bias_pct / 100)
        )
        q["model_runoff_ratio_change"] = (
            q.runoff_ratio_ratio
            * (1 + v.volume_bias_pct / 100)
            / (1 + f.volume_bias_pct / 100)
        )
        q["log_residual_change"] = 2 * np.log(q.rmse_ratio)
        q["log_variance_effect"] = -2 * np.log(q.sd_ratio)
        q["log_nse_error_change"] = np.log((1 - v.nse) / (1 - f.nse))
        np.testing.assert_allclose(
            q.log_residual_change + q.log_variance_effect,
            q.log_nse_error_change,
            atol=1e-10,
        )
        np.testing.assert_allclose(q.sd_ratio, v.sigma_m3s / f.sigma_m3s, rtol=1e-10)
        q["validation_nse_if_fit_variance"] = 1 - (1 - f.nse) * q.rmse_ratio**2
        q["validation_nse_if_fit_rmse"] = 1 - (1 - f.nse) / q.sd_ratio**2
        result.append(q.reset_index())
    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    stats = pd.DataFrame(
        [row for g in table("sources.csv").gauge for row in records(g)]
    )
    changes_df = changes(stats)
    write(stats, "climate.csv")
    write(changes_df, "climate_shifts.csv")
