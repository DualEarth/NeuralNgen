"""Inventory paired hourly records before the locked validation and test years."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path("/data/CAMELS_US/hourly")
SOURCES = Path("/data/ngen/owp_snow/manifest.json")


def inventory(g):
    path = DATA / "usgs_streamflow" / f"{g}-usgs-hourly.csv"
    obs = pd.read_csv(
        path, usecols=["date", "QObs(mm/h)"], index_col="date", parse_dates=True
    ).iloc[:, 0]
    assert not obs.index.duplicated().any()
    (path,) = (DATA / "aorc_hourly_1980_2024").glob(f"{g}_*.csv")
    forcing = pd.read_csv(
        path,
        usecols=["time", "APCP_surface", "TMP_2maboveground"],
        index_col="time",
        parse_dates=True,
    )
    assert not forcing.index.duplicated().any()
    date = pd.date_range("1989-10-01", "2011-10-01", freq="h", inclusive="left")
    y = obs.reindex(date)
    x = forcing.reindex(date)
    valid_x = (
        np.isfinite(x).all(axis=1) & (x.APCP_surface >= 0) & (x.TMP_2maboveground > 0)
    )
    valid_y = np.isfinite(y) & (y >= 0)
    fit = pd.DataFrame(
        {"weather": valid_x, "labels": valid_y, "paired": valid_x & valid_y}
    )
    per_year = fit.groupby(date.year + (date.month >= 10)).sum()
    per_year["gauge"] = g
    per_year["hours"] = fit.groupby(date.year + (date.month >= 10)).size()
    return per_year.rename_axis("wy").reset_index()


def main():
    plan = json.loads(SOURCES.read_text())
    assert not plan["train"].keys() & plan["holdout"].keys()
    df = pd.concat([inventory(g) for g in plan["train"]], ignore_index=True)
    df.to_csv(HERE / "coverage.csv", index=False)
    out = df.groupby("wy").agg(
        weather=("weather", "sum"),
        paired=("paired", "sum"),
        hours=("hours", "sum"),
        no_data=("paired", lambda s: (s == 0).sum()),
        at_least_6_months=("paired", lambda s: (s >= 4380).sum()),
    )
    out["paired_pct"] = 100 * out.paired / out.hours
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
