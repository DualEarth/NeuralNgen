"""Regenerate the regional audit from the completed workstation runs.

Run with Python, NumPy and pandas. No model is loaded or fitted. Check the
frozen predictions against the independently packaged pairs before writing
summaries. All discharge series and model files remain in runs/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS = HERE.parent / "runs"
OLD = RUNS / "owp_snow_distributed_v10"
NEW = RUNS / "owp_snow_distributed_v11"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoints():
    """Summarize source outcomes per gauge before consulting transfer records."""
    results = []
    for version, run in (("v10", OLD), ("v11", NEW)):
        history = pd.read_csv(run / "validation_history.csv")
        for number, group in history.groupby("pass_count"):
            check(group.location_id.nunique() == len(group) == 41, "Source gauge IDs")
            results.append(
                {
                    "version": version,
                    "pass_count": number,
                    "gauges": len(group),
                    "hours": group.valid.sum(),
                    "joint": (
                        (group.nse >= 0.5) & (group.volume_bias_pct.abs() <= 25)
                    ).sum(),
                    "median_nse": group.nse.median(),
                    "median_absolute_bias_pct": group.volume_bias_pct.abs().median(),
                    "mean_normalized_mse": group.normalized_mse.mean(),
                    "epoch": group.epoch.iloc[0],
                }
            )
    table = pd.DataFrame(results)
    earlier = table.query("version == 'v10'").sort_values(
        ["mean_normalized_mse", "pass_count"]
    )
    current = table.query("version == 'v11'").sort_values(
        ["joint", "median_nse", "median_absolute_bias_pct", "pass_count"],
        ascending=[False, False, True, True],
    )
    for records, run in ((earlier, OLD), (current, NEW)):
        saved = json.loads((run / "best.json").read_text())
        check(records.iloc[0].epoch == saved["epoch"], "Different source selection")
    return table, int(current.iloc[0].pass_count)


def local(selected):
    study = json.loads((NEW / "study.json").read_text())
    info = study["basins"]
    replacements = [
        (b["camels_hourly"]["gauge_id"], r["utc"], r["feature"])
        for b in info
        for r in b["camels_hourly"]["history"]["replacements"]
    ]
    inputs = pd.DataFrame(replacements, columns=["gauge", "hour", "field"])
    passes = pd.read_csv(NEW / "passes.csv")
    all_ids = [i for b in info for i in b["network"]["divide_ids"]]
    check(len(set(all_ids)) == len(all_ids) == 2348, "Repeated source divide")
    check(passes["pass"].tolist() == list(range(1, 15)), "Incomplete chronology")
    check(passes.updates.eq(522).all(), "Missing updates")
    reaches = []
    for p in passes["pass"]:
        df = pd.read_csv(NEW / f"training_signal-{p:03}.csv")
        check(sorted(df.divide_id) == sorted(all_ids), "Divide identity")
        check(df.positive_signal_windows.le(df.observed_windows).all(), "Window count")
        reaches.append(
            {
                "pass_count": p,
                "positive_windows": df.positive_signal_windows.sum(),
                "observed_windows": df.observed_windows.sum(),
                "reached_divides": df.positive_signal_windows.gt(0).sum(),
                "min_fraction": (
                    df.positive_signal_windows / df.observed_windows
                ).min(),
            }
        )
    epoch = json.loads((NEW / "best.json").read_text())["epoch"]
    audit = pd.read_csv(NEW / f"runoff_audit-{epoch:03}.csv")
    check(sorted(audit.divide_id) == sorted(all_ids), "Incomplete local audit")
    fits = pd.read_csv(NEW / "fitting_history.csv")
    fitted = fits[fits.pass_count == selected]
    meta = {
        "source_basins": len(info),
        "divides": len(all_ids),
        "cells": sum(b["channel_cells"] for b in info),
        "training_labels": fitted.valid.sum(),
        "smallest_training_count": fitted.valid.min(),
        "smallest_validation_count": min(b["validation_observations"][0] for b in info),
        "replaced_stations": inputs.gauge.nunique(),
        "replaced_station_hours": len(inputs[["gauge", "hour"]].drop_duplicates()),
        "temperature_replacements": inputs.field.eq("TMP_2maboveground").sum(),
        "precipitation_replacements": inputs.field.eq("APCP_surface").sum(),
        "selected_pass": selected,
        "fitting_median_nse": fitted.nse.median(),
        "fitting_median_absolute_bias_pct": fitted.volume_bias_pct.abs().median(),
        "fitting_joint": (
            (fitted.nse >= 0.5) & (fitted.volume_bias_pct.abs() <= 25)
        ).sum(),
        "inactive_divides": audit.train_active_fraction.eq(0).sum(),
        "sparse_divides": audit.train_active_fraction.lt(0.01).sum(),
        "dry_week13_max_mm_h": audit.dry_week13_max_mm_h.max(),
        "sustained_excess_divides": audit.sustained_excess.sum(),
    }
    curves = pd.read_csv(NEW / "travel_response.csv")
    check(
        len(curves) == 123
        and not curves.duplicated(["location_id", "rate_mm_h"]).any(),
        "Response table",
    )
    return {
        "v11_sources": pd.DataFrame([meta]),
        "v11_signals": passes.merge(
            pd.DataFrame(reaches), on="pass_count", validate="one_to_one"
        ),
        "v11_responses": curves,
    }


def transfer():
    """Pair by clock and gauge. Retain genuine zero discharges."""
    pairs = pd.read_csv(DATA / "transfer.csv", dtype={"usgs_id": str})
    check(len(pairs) == pairs.usgs_id.nunique() == 26, "Spatial panel")
    clock = pd.date_range("2009-01-01", "2013-10-01", freq="h", inclusive="left")
    intervals = [
        ("full", "2009-01-01", "2013-10-01"),
        ("train", "2009-01-01", "2011-10-01"),
        ("validation", "2011-10-01", "2012-10-01"),
        ("test", "2012-10-01", "2013-10-01"),
    ]
    results = []
    for row in pairs.itertuples():
        reference = None
        for version, run in (("v10", OLD), ("v11", NEW)):
            series = pd.read_csv(
                run / "holdout" / f"{row.usgs_id}.csv",
                index_col="time",
                parse_dates=True,
            )
            check(series.index.equals(clock), f"Clock at {row.usgs_id}")
            actual = series.observed_m3s
            if reference is not None:
                pd.testing.assert_series_equal(reference, actual)
            reference = actual
            check(np.isfinite(series.predicted_m3s).all(), "Nonfinite prediction")
            for period, start, stop in intervals:
                keep = (clock >= start) & (clock < stop) & actual.notna()
                y, p = actual[keep], series.predicted_m3s[keep]
                nse = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                bias = 100 * (p - y).sum() / y.sum()
                passed = nse >= 0.5 and abs(bias) <= 25
                if period == "test":
                    check(
                        len(y) == row.valid_hours
                        and passed == getattr(row, "passed_" + version),
                        "Test mask or joint decision",
                    )
                    np.testing.assert_allclose(
                        [nse, bias],
                        [
                            getattr(row, "nse_" + version),
                            getattr(row, "bias_pct_" + version),
                        ],
                        rtol=1e-8,
                        atol=1e-9,
                    )
                results.append(
                    {
                        "version": version,
                        "period": period,
                        "gauge": row.usgs_id,
                        "valid": len(y),
                        "nse": nse,
                        "absolute_bias_pct": abs(bias),
                        "joint": passed,
                    }
                )
    return (
        pd.DataFrame(results)
        .groupby(["version", "period"], sort=False)
        .agg(
            gauges=("gauge", "nunique"),
            observations=("valid", "sum"),
            median_nse=("nse", "median"),
            median_absolute_bias_pct=("absolute_bias_pct", "median"),
            joint=("joint", "sum"),
        )
        .reset_index()
    )


if __name__ == "__main__":
    source, selection = checkpoints()
    tables = {"v11_selection": source, **local(selection), "v11_transfer": transfer()}
    for name, table in tables.items():
        table.to_csv(DATA / f"{name}.csv", index=False, float_format="%.12g")
        print(name, len(table))
