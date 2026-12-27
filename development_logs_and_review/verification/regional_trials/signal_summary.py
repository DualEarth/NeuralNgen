"""Summarize a committed regional training signal audit without double counting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from panels import HERE, OUT


def summarize(run):
    meta = json.loads((run / "study.json").read_text())
    passes = pd.read_csv(run / "passes.csv")
    rows = []
    for basin in meta.get("basins", [meta]):
        network = basin["network"]
        for d, a in zip(network["divide_ids"], network["area_km2"]):
            rows.append(
                {
                    "gauge_id": basin["camels_hourly"]["gauge_id"],
                    "divide_id": d,
                    "area_km2": a,
                }
            )
    areas = pd.DataFrame(rows)
    assert areas.divide_id.is_unique and (areas.area_km2 > 0).all()
    results = []
    for record in passes.itertuples():
        step = record.pass_count
        signals = pd.read_csv(
            run / f"training_signal-{step:03d}.csv",
            dtype={"gauge_id": str, "divide_id": str},
        )
        assert signals[["gauge_id", "divide_id"]].equals(
            areas[["gauge_id", "divide_id"]]
        )
        active = signals.positive_signal_windows
        assert (active >= 0).all() and (active <= signals.signal_windows).all()
        assert (signals.signal_windows <= signals.observed_windows).all()
        assert (active == 0).sum() == record.divides_without_positive_signal
        for gauge, group in signals.groupby("gauge_id"):
            area = areas.loc[group.index, "area_km2"].to_numpy()
            w = area / area.sum()
            assert (
                group.observed_gauge_mm.nunique()
                == group.observed_windows.nunique()
                == 1
            )
            windows = int(group.observed_windows.iloc[0])
            volume = float(group.observed_gauge_mm.iloc[0])
            assert volume > 0 and windows > 0
            amount = group.gauge_mm_without_positive_signal.to_numpy()
            assert np.all(amount >= 0) and np.all(amount <= volume + 1e-9)
            results.append(
                {
                    "pass_count": step,
                    "gauge": gauge,
                    "divides": len(w),
                    "area_km2": area.sum(),
                    "observed_weeks": windows,
                    "measured_mm": volume,
                    "rate_coverage_pct": 100
                    * float(w @ group.signal_windows)
                    / windows,
                    "active_coverage_pct": 100
                    * float(w @ group.positive_signal_windows)
                    / windows,
                    "water_coverage_pct": 100 * (1 - w @ amount / volume),
                    "min_divide_water_pct": 100 * (1 - amount.max() / volume),
                    "area_without_positive_signal_pct": 100
                    * float(w @ (group.positive_signal_windows == 0)),
                }
            )
    table = pd.DataFrame(results)
    assert table.groupby("gauge").measured_mm.nunique().eq(1).all()
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?", default=OUT / "production_pilot")
    args = parser.parse_args()
    df = summarize(args.run)
    name = (
        HERE / "workflow_signal.csv"
        if args.run.resolve() == (OUT / "production_pilot").resolve()
        else args.run / "training_signal.csv"
    )
    df.to_csv(name, index=False, float_format="%.9g")
    print(
        df.groupby("pass_count")
        .agg(
            gauges=("gauge", "size"),
            median_active=("active_coverage_pct", "median"),
            minimum_active=("active_coverage_pct", "min"),
            median_water=("water_coverage_pct", "median"),
            minimum_water=("water_coverage_pct", "min"),
            worst_divide=("min_divide_water_pct", "min"),
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
