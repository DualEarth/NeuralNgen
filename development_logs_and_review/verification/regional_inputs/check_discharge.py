"""Compare hourly observations to local USGS sub-hourly data on the UTC clock."""

import numpy as np
import pandas as pd
from source_data import CAMELS, CLOCK, PERIODS, START, STOP, series, sources, write

CFS = 0.028316846592
TZ = {
    "EST": -5,
    "EDT": -4,
    "CST": -6,
    "CDT": -5,
    "MST": -7,
    "MDT": -6,
    "PST": -8,
    "PDT": -7,
}
RDB = CAMELS / "15min/usgs_15min_rdb_by_year"


def raw(gauge, year):
    path = RDB / f"{gauge}_{year}.rdb"
    data = pd.read_csv(path, sep="\t", comment="#", dtype=str)
    data = data.iloc[1:]
    if data.empty:
        return None
    assert (data.site_no == gauge).all()
    (q,) = [c for c in data if c.endswith("_00060")]
    offset = data.tz_cd.map(TZ)
    assert offset.notna().all(), set(data.tz_cd)
    utc = pd.to_datetime(data.datetime) - pd.to_timedelta(offset, unit="h")
    keep = (utc >= START) & (utc < STOP)
    discharge = pd.to_numeric(data[q], errors="coerce")
    return (
        pd.DataFrame(
            {
                "raw": discharge.mask(discharge < 0) * CFS,
                "offset": offset,
                "flag": data[f"{q}_cd"],
                "utc": utc,
            }
        )
        .loc[keep]
        .set_index("utc")
    )


def scan(gauge):
    ats = pd.concat([raw(gauge, year) for year in range(2008, 2013)]).sort_index()
    # Local USGS extraction years overlap near Jan 1 in some archives.
    duplicate_rows = int(ats.index.duplicated().sum())
    repeated = ats.index.duplicated(keep=False)
    ambiguous = ats.raw[repeated].groupby(level=0).nunique().gt(1).sum()
    ats = ats[~ats.index.duplicated()]
    hourly = ats.groupby(ats.index.floor("h")).agg(
        rebuilt=("raw", "mean"), samples=("raw", "count"), rz=("offset", "first")
    )
    df = series(gauge).join(hourly.reindex(CLOCK))
    records = []
    for period, (lo, hi) in PERIODS.items():
        a = df[(df.index >= lo) & (df.index < hi)]
        raw_valid = a.rebuilt.notna()
        valid = a.obs.notna()
        common = raw_valid & valid
        err = (a.obs - a.rebuilt)[common]
        # Use the identical hour set for all lags. Score only where an entire
        # +/-12 h neighborhood lies in the same period and has valid raw means.
        full = valid & a.rebuilt.rolling(25, center=True).count().eq(25)
        assert full.sum() > 24
        rms = {
            lag: np.sqrt(np.mean(np.square((a.obs - a.rebuilt.shift(-lag))[full])))
            for lag in range(-12, 13)
        }
        selected = min(rms, key=rms.get)
        unmatched = a.index[valid & ~raw_valid]
        fall_back = (
            (unmatched.month == 11) & (unmatched.day <= 7) & (unmatched.dayofweek == 6)
        )
        records.append(
            {
                "gauge": gauge,
                "period": period,
                "duplicates_both_periods": duplicate_rows,
                "conflicting_duplicate_times_both_periods": ambiguous,
                "unmatched_first_sunday_nov": fall_back.sum(),
                "hourly_valid": valid.sum(),
                "raw_valid": raw_valid.sum(),
                "common": common.sum(),
                "hourly_only": (valid & ~raw_valid).sum(),
                "raw_only": (~valid & raw_valid).sum(),
                "hourly_count_lt4": (valid & (a["count"] < 4)).sum(),
                "count_mismatch": (common & (a.samples != a["count"])).sum(),
                "zone_mismatch": (common & (a.rz != a.offset)).sum(),
                "same_within_1e_6_m3s": (err.abs() <= 1e-6).sum(),
                "mae_m3s": err.abs().mean(),
                "max_error_m3s": err.abs().max(),
                "vol_diff_pct": 100 * err.sum() / a.rebuilt[common].sum(),
                "full_hours": full.sum(),
                "best_lag_h": selected,
                "rmse_best_m3s": rms[selected],
                "rmse_zero_m3s": rms[0],
                "rmse_minus1_m3s": rms[-1],
                "rmse_plus1_m3s": rms[1],
            }
        )
    return records


if __name__ == "__main__":
    rows = []
    for gauge in sources():
        print("USGS", gauge, flush=True)
        rows.extend(scan(gauge))
    write(rows, "usgs_alignment.csv")
