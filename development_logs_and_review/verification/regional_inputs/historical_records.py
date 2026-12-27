"""Compare 2012 weather novelty under two histories, holding v10 errors fixed."""

import argparse

import numpy as np
import pandas as pd
from decompose import PASSES, REPLAY, read
from source_data import CLOCK, HERE, RUN, STOP, TMP, TRAIN, VALIDATION, series, table


def archive(gauge):
    with np.load(REPLAY / f"history/{gauge}.npz") as f:
        assert f["gauge"].item() == gauge
        dates = pd.DatetimeIndex(f["time"])
        assert dates.equals(
            pd.date_range("2000-10-01", STOP, freq="h", inclusive="left")
        )
        assert dates[f["fit"].item()] == pd.Timestamp("2001-10-01")
        assert dates[f["validation"].item()] == VALIDATION
        x = f["weather"]
        y = f["observed"]
    assert np.isfinite(x).all() and x[:, 0].min() >= 0
    old = series(gauge)
    np.testing.assert_allclose(old[["p", "t"]], x[-len(old) :], atol=1e-11)
    np.testing.assert_allclose(old.obs, y[-len(old) :], atol=1e-10, equal_nan=True)
    return pd.DataFrame(
        {"p": x[:, 0], "t": x[:, 1] - 273.15, "known": np.isfinite(y)}, index=dates
    )


def trailing(mask):
    """Record in [t-167h, t], restricting new records to the validation period."""
    return pd.Series(mask).rolling(168, min_periods=1).max().to_numpy().astype(bool)


def bounds(fitting, validation, key):
    if key in ("wet", "hot"):
        return fitting.max(), validation.max(), validation > fitting.max()
    return fitting.min(), validation.min(), validation < fitting.min()


def no_joint_example(training, validation):
    """Mark rows with no single fit hour at least as wet at all three scales."""
    order = np.argsort(training[:, 0])
    train = training[order]
    rain7 = np.unique(train[:, 1])
    train_index = np.searchsorted(rain7, train[:, 1])
    val_index = np.searchsorted(rain7, validation[:, 1])
    upper = np.full(len(rain7) + 1, -np.inf)
    last = len(train)
    result = np.empty(len(validation), dtype=bool)
    # Descending 24 h thresholds add eligible training hours only once.
    # Suffix maxima query the wettest 30 d total at a 7 d threshold.
    for limit in np.unique(validation[:, 0])[::-1]:
        start = np.searchsorted(train[:, 0], limit)
        np.maximum.at(upper, train_index[start:last], train[start:last, 2])
        last = start
        maximum = np.maximum.accumulate(upper[::-1])[::-1]
        subset = validation[:, 0] == limit
        result[subset] = maximum[val_index[subset]] < validation[subset, 2]
    return result


def records(gauge, data):
    # Clock starts cover a complete 30 days of history before either fit period.
    val = data.index >= VALIDATION
    calendar = data.resample("MS").agg({"p": "sum", "t": "mean"}).round(7)
    validation = calendar[calendar.index >= VALIDATION]
    assert len(validation) == 12
    values = {}
    for duration in (24, 72, 168, 720):
        window = data.rolling(duration)
        values[(duration, "p")] = window.p.sum().round(7)
        values[(duration, "t")] = window.t.mean().round(7)
    joint = np.column_stack([values[(duration, "p")] for duration in (24, 168, 720)])
    # Require a complete view into the following 7 days for the sensitivity to
    # supervised exposure. Insufficient future hours at the split count as missing.
    at_fit_end = data.known.where(~val, False)
    enough = at_fit_end.iloc[::-1].rolling(168).sum().iloc[::-1].ge(0.9 * 168)
    for label, start in (("original", TRAIN), ("decade", pd.Timestamp("2001-10-01"))):
        fit = (data.index >= start) & ~val
        monthly = calendar[(calendar.index >= start) & (calendar.index < VALIDATION)]
        wet_any = []
        wet_supervised = []
        for duration in (24, 72, 168, 720):
            for field, which in (("p", ("wet", "dry")), ("t", ("hot", "cold"))):
                x = values[(duration, field)]
                assert x[fit | val].notna().all()
                for kind in which:
                    fit_limit, val_limit, mask = bounds(x[fit], x[val], kind)
                    if kind == "wet":
                        wet_any.append(mask)
                        wet_supervised.append(bounds(x[fit & enough], x[val], kind)[2])
                    if duration in (168, 720):
                        key = {
                            "gauge": gauge,
                            "history": label,
                            "interval": f"{duration // 24}d",
                            "type": kind,
                            "fit_bound": fit_limit,
                            "validation_bound": val_limit,
                            "record_months": None,
                        }
                        yield key, mask.to_numpy()
        # Also check whether a single accumulation sets a record at any duration.
        for kind, conditions in (("wet", wet_any), ("wet_with_labels", wet_supervised)):
            yield (
                {
                    "gauge": gauge,
                    "history": label,
                    "interval": "1_3_7_30d",
                    "type": kind,
                    "fit_bound": None,
                    "validation_bound": None,
                    "record_months": None,
                },
                np.logical_or.reduce(conditions),
            )
        # An old 1 d record and a different old 30 d record do not imply an
        # example with both. Compare simultaneous rain totals within a station.
        novelty = no_joint_example(joint[fit], joint[val])
        single = np.logical_or.reduce([wet_any[j] for j in (0, 2, 3)])
        assert (novelty | ~single).all()
        yield (
            {
                "gauge": gauge,
                "history": label,
                "interval": "1_7_30d",
                "type": "no_joint_example",
                "fit_bound": None,
                "validation_bound": None,
                "record_months": None,
            },
            novelty,
        )
        # The calendar-month flag uses that month's complete weather. This is
        # a retrospective grouping, with no use as a model input.
        for field, which in (("p", ("wet", "dry")), ("t", ("hot", "cold"))):
            for kind in which:
                months = []
                for month in range(1, 13):
                    train = monthly.loc[monthly.index.month == month, field]
                    check = validation.loc[validation.index.month == month, field]
                    assert len(train) > 0 and len(check) == 1
                    if bounds(train, check, kind)[2].iloc[0]:
                        months.append(month)
                yield (
                    {
                        "gauge": gauge,
                        "history": label,
                        "interval": "calendar_month",
                        "type": kind,
                        "fit_bound": None,
                        "validation_bound": None,
                        "record_months": len(months),
                    },
                    data.index[val].month.isin(months),
                )


def errors(station, predictions, ids):
    df = series(station.gauge)
    val = CLOCK >= VALIDATION
    y = df.depth.to_numpy()[val]
    fit = df.depth.to_numpy()[(CLOCK >= TRAIN) & ~val]
    scale = np.nanstd(fit) + 0.1
    maps = []
    for epoch, mode in ids:
        if epoch == 1 and mode == "routed":
            # The selected v10 archive already includes this hydrograph.
            q = predictions.loc[station.location]
            assert pd.DatetimeIndex(q.time).equals(CLOCK[val])
            np.testing.assert_allclose(
                q.observed_m3s, df.obs[val], equal_nan=True, atol=1e-10
            )
            sim = q.predicted_m3s.to_numpy() * 3.6 / station.area_km2
        else:
            sim = read(station, epoch, mode).pred.to_numpy()[val]
        assert np.isfinite(sim).all()
        maps.append((sim - y) ** 2)
    return np.isfinite(y), np.nan_to_num(np.stack(maps)), scale


def summary(gauge_stats, err):
    dims = ["history", "interval", "type"]
    gauges = (
        gauge_stats.groupby(dims)
        .agg(
            basins=("record_hours", lambda x: int((x > 0).sum())),
            calendar_months=("record_months", "sum"),
            hours=("record_hours", "sum"),
            observed_hours=("record_valid", "sum"),
            mean_valid_pct=("valid_pct", "mean"),
            exposure_mean_valid_pct=("week_valid_pct", "mean"),
        )
        .reset_index()
    )
    gauges.loc[gauges.interval != "calendar_month", "calendar_months"] = np.nan
    stats = (
        err.groupby(dims + ["mode", "pass_count"])
        .agg(
            mean_sse_pct=("sse_pct", "mean"),
            exposure_mean_sse_pct=("week_sse_pct", "mean"),
            mean_loss=("loss", "mean"),
            mean_loss_contribution=("subset_loss", "mean"),
            exposure_loss_contribution=("week_loss", "mean"),
        )
        .reset_index()
    )
    stats["loss_pct"] = 100 * stats.mean_loss_contribution / stats.mean_loss
    stats["exposure_loss_pct"] = (
        100 * stats.exposure_loss_contribution / stats.mean_loss
    )
    return stats.merge(gauges, on=dims, validate="many_to_one")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--available",
        action="store_true",
        help="Allow incomplete replay and write diagnostics only to scratch",
    )
    args = parser.parse_args()
    sources = table("sources.csv")
    ids = []
    for epoch in PASSES:
        ids.append((epoch, "direct"))
        complete = epoch == 1 or all(
            (REPLAY / f"e{epoch}/{g}.npz").is_file() for g in sources.gauge
        )
        if complete or not args.available:
            ids.append((epoch, "routed"))
    predictions = pd.read_csv(
        RUN / "epoch-001/validation_predictions.csv",
        float_precision="round_trip",
        parse_dates=["time"],
        index_col="location_id",
    )
    assert set(predictions.index) == set(sources.location)
    gauges = []
    residual = []
    for station in sources.itertuples():
        valid, sse, scale = errors(station, predictions, ids)
        normalizer = scale**2 * valid.sum()
        total = sse.sum(axis=1)
        for key, flag in records(station.gauge, archive(station.gauge)):
            later = flag if key["interval"] == "calendar_month" else trailing(flag)
            gauges.append(
                {
                    **key,
                    "record_hours": flag.sum(),
                    "record_valid": (flag & valid).sum(),
                    "valid_pct": 100 * flag[valid].mean(),
                    "week_valid_pct": 100 * later[valid].mean(),
                }
            )
            event = sse[:, flag].sum(axis=1)
            lagged = sse[:, later].sum(axis=1)
            for i, (epoch, mode) in enumerate(ids):
                residual.append(
                    {
                        **key,
                        "mode": mode,
                        "pass_count": PASSES[epoch],
                        "sse_pct": 100 * event[i] / total[i],
                        "week_sse_pct": 100 * lagged[i] / total[i],
                        "loss": total[i] / normalizer,
                        "subset_loss": event[i] / normalizer,
                        "week_loss": lagged[i] / normalizer,
                    }
                )
    dest = TMP if args.available else HERE
    raw = pd.DataFrame(gauges)
    errors_table = pd.DataFrame(residual)
    # Every legacy value is preserved over the common clock, so extending
    # training history can only narrow the set of periods called records.
    counts = raw.pivot(
        index=["gauge", "interval", "type"], columns="history", values="record_hours"
    )
    assert (counts.decade <= counts.original).all()
    records_summary = summary(raw, errors_table)
    baseline = (
        table("selection_folds.csv").query("sample=='all'").set_index("pass_count")
    )
    routed = records_summary.query("mode=='routed'")
    np.testing.assert_allclose(routed.mean_loss, baseline.loc[routed.pass_count].loss)
    raw.to_csv(dest / "historical_records.csv", index=False, float_format="%.10g")
    errors_table.to_csv(
        TMP / "records_by_station.csv", index=False, float_format="%.10g"
    )
    records_summary.to_csv(
        dest / "record_effects.csv", index=False, float_format="%.10g"
    )
    print(
        records_summary.query("pass_count==162 & mode=='direct'")[
            [
                "history",
                "interval",
                "type",
                "basins",
                "hours",
                "mean_valid_pct",
                "exposure_mean_valid_pct",
                "loss_pct",
                "exposure_loss_pct",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
