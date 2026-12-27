"""Cross-check volume sampling and precipitation against local daily archives."""

import numpy as np
import pandas as pd
from check_discharge import CFS
from source_data import CAMELS, PERIODS, TMP, series, table, write


def daily_usgs(gauge):
    (path,) = (CAMELS / "usgs_streamflow").glob(f"*/{gauge}_streamflow_qc.txt")
    records = pd.read_csv(
        path,
        sep=r"\s+",
        names=["gauge", "year", "month", "day", "cfs", "qc"],
        dtype={"gauge": str},
    )
    assert records.gauge.eq(gauge).all()
    records.index = pd.to_datetime(records[["year", "month", "day"]])
    records["q"] = records.cfs.mask(records.cfs < 0) * CFS
    records["est"] = records.qc.str.contains("e", case=False, na=False)
    assert records.index.is_unique
    return records[["q", "est"]]


def daily_precip(gauge):
    (path,) = (CAMELS / "basin_mean_forcing/daymet").glob(
        f"*/{gauge}_lump_cida_forcing_leap.txt"
    )
    data = pd.read_csv(path, skiprows=3, sep=r"\s+")
    data.columns = data.columns.str.lower().str.replace("mnth", "month")
    data.index = pd.to_datetime(data[["year", "month", "day"]])
    assert data.index.is_unique
    return data["prcp(mm/day)"].rename("daymet")


def sampling(station):
    hourly = series(station.gauge).dropna(subset=["obs"])
    assert hourly.offset.notna().all()
    # The CSV's reported local date is used only to check sampling of daily means.
    local = hourly.index + pd.to_timedelta(hourly.offset.to_numpy(), unit="h")
    grouped = hourly.groupby(local.floor("D")).obs.agg(["mean", "count"])
    daily = daily_usgs(station.gauge).join(grouped)
    records = []
    for name, (lo, hi) in PERIODS.items():
        # Leave the final local day out of each period to avoid straddling UTC boundaries.
        days = pd.date_range(lo, hi - pd.Timedelta(days=2))
        x = daily.reindex(days)
        valid = x.dropna(subset=["q"])
        complete = valid[valid["count"] >= 23]
        missing = valid[valid["count"].isna()]
        weighted = np.average(valid.q, weights=valid["count"].fillna(0))
        difference = complete["mean"] - complete.q
        depth = 3.6 * 24 / station.area_km2
        records.append(
            {
                "gauge": station.gauge,
                "period": name,
                "days": len(days),
                "daily_valid": len(valid),
                "estimated_days": int(valid.est.sum()),
                "days_without_hourly": len(missing),
                "estimated_without_hourly": int(missing.est.sum()),
                "daily_mm_d": depth * valid.q.mean(),
                "daily_with_hourly_weights_mm_d": depth * weighted,
                "daily_without_hourly_mm_d": depth * missing.q.mean(),
                "sample_mean_bias_pct": 100 * (weighted / valid.q.mean() - 1),
                "complete_days": len(complete),
                "paired_nse": 1 - difference.pow(2).mean() / complete.q.var(ddof=0),
                "paired_vol_bias_pct": 100 * difference.sum() / complete.q.sum(),
            }
        )
    return records


def rainfall(gauge):
    source = series(gauge)
    with np.load(TMP / f"{gauge}_references.npz") as refs:
        hourly = pd.DataFrame(
            {"v10": source.p, "other": refs["other"], "nldas": refs["nldas"]}
        )
    frame = hourly.resample("D").sum(min_count=24).join(daily_precip(gauge))
    records = []
    for name, (lo, hi) in PERIODS.items():
        # Match the shorter alternative AORC archive. Drop the final date so a
        # daily reference product cannot import weather from the next period.
        start = max(lo, pd.Timestamp("2010-01-01"))
        x = frame.loc[start : hi - pd.Timedelta(days=2)]
        assert np.isfinite(x[["other", "v10", "daymet"]]).all().all()
        assert x.min().min() >= 0
        window = x.rolling(14).sum()
        peak = window.v10.idxmax()
        row = {"gauge": gauge, "period": name, "days": len(x), "peak_14d_end_day": peak}
        for product in x.columns:
            row[f"{product}_total_mm"] = x[product].sum(min_count=len(x))
            row[f"{product}_peak_mm"] = window.loc[peak, product]
            row[f"{product}_max_within_2d"] = window.loc[
                peak - pd.Timedelta(days=2) : peak + pd.Timedelta(days=2), product
            ].max()
        for product in ["v10", "other", "nldas"]:
            row[f"{product}_daymet_r14"] = window[product].corr(window.daymet)
        records.append(row)
    return records


if __name__ == "__main__":
    flow = []
    rain = []
    for station in table("sources.csv").itertuples():
        print(station.gauge, flush=True)
        flow.extend(sampling(station))
        rain.extend(rainfall(station.gauge))
    write(flow, "daily_sampling.csv")
    write(rain, "daily_weather.csv")
