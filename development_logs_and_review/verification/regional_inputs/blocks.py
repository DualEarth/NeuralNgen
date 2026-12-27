"""Probe validation checkpoint and weather sensitivity to synchronous time blocks."""

import argparse

import numpy as np
import pandas as pd
from check_selection import winners
from decompose import PASSES, read
from source_data import (
    CLOCK,
    HERE,
    RUN,
    STOP,
    TMP,
    TRAIN,
    VALIDATION,
    series,
    table,
    write,
)

VAL = CLOCK >= VALIDATION
FIT = (CLOCK >= TRAIN) & ~VAL
TIMES = CLOCK[VAL]
DURATIONS = (24, 72, 168, 720, 2160)
PASS_COUNTS = tuple(PASSES.values())


def windows():
    # Preserve a common clock over all stations, including observations with gaps.
    records = [("all", 0, 0)]
    records.extend(("week", i, i + 168) for i in range(0, len(TIMES) - 167, 24))
    for kind, step in [("month", 1), ("quarter", 3)]:
        start = VALIDATION
        while start < STOP:
            stop = start + pd.DateOffset(months=step)
            lo = TIMES.searchsorted(start)
            hi = TIMES.searchsorted(stop)
            records.append((kind, lo, hi))
            start = stop
    return pd.DataFrame(records, columns=["type", "lo", "hi"])


def omitted(values, lo, hi):
    sums = np.cumsum(np.append(0.0, values), dtype=np.float64)
    return sums[-1] - (sums[hi] - sums[lo])


def scoring(df, windows):
    lo = windows.lo.to_numpy()
    hi = windows.hi.to_numpy()
    valid = (VAL & df.depth.notna()).to_numpy()[VAL]
    y = df.depth.to_numpy()[VAL]
    z = df.pred.to_numpy()[VAL]
    scale = np.nanstd(df.depth.to_numpy()[FIT]) + 0.1
    n = omitted(valid, lo, hi)
    volume = omitted(np.where(valid, y, 0), lo, hi)
    centered = np.where(valid, y - np.nanmean(y), 0)
    sst = omitted(centered**2, lo, hi) - omitted(centered, lo, hi) ** 2 / np.maximum(
        n, 1
    )
    valid_remain = (n > 1) & (sst > 1e-10) & (volume > 1e-10)
    err = np.where(valid, z - y, 0)
    sse = omitted(err**2, lo, hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        nse = 1 - sse / sst
        bias = 100 * omitted(err, lo, hi) / volume
        loss = sse / (scale**2 * n)
    x = np.stack((nse, bias, loss), axis=1)
    x[~valid_remain] = np.nan
    return x


def rolling_rain(gauge):
    df = series(gauge)
    records = []
    wet = []
    dry = []
    for hours in DURATIONS:
        # CSV inputs are rounded to 0.1 mm. Avoid a spurious record from roundoff.
        sums = df.p.rolling(hours).sum().round(1)
        fit = sums[FIT].dropna()
        val = sums[VAL]
        assert np.isfinite(val).all()
        upper = fit.max()
        lower = fit.min()
        recent = sums.rolling(168).max().loc[VAL]
        lowest = sums.rolling(168).min().loc[VAL]
        wet.append((recent > upper).to_numpy())
        dry.append((lowest < lower).to_numpy())
        records.append(
            {
                "gauge": gauge,
                "duration_h": hours,
                "fit_hours": len(fit),
                "fit_min": lower,
                "fit_max": upper,
                "validation_min": val.min(),
                "validation_max": val.max(),
                "validation_max_time": val.idxmax(),
                "validation_min_time": val.idxmin(),
                "wet_hours": (val > upper).sum(),
                "dry_hours": (val < lower).sum(),
            }
        )
    # Separate membership in very wet and dry spells. These are overlapping diagnostics.
    return records, {
        "wet_1d_to_30d": np.logical_or.reduce(wet[:4]),
        "wet_90d": wet[-1],
        "dry_90d": dry[-1],
        "outside_1d_to_90d": np.logical_or.reduce(wet + dry),
    }


def shifts(df, masks):
    y = df.depth.to_numpy()[VAL]
    z = df.pred.to_numpy()[VAL]
    scale = np.nanstd(df.depth.to_numpy()[FIT]) + 0.1
    valid = np.isfinite(y)
    ss = np.square(z - y)
    result = []
    for name, mask in masks.items():
        use = valid & mask
        loss = ss[use].sum()
        result.append(
            {
                "weather": name,
                "record_hours": use.sum(),
                "valid": valid.sum(),
                "hours_pct": 100 * use.sum() / valid.sum(),
                "sse_pct": 100 * loss / ss[valid].sum(),
                "loss_contribution": loss / valid.sum() / scale**2,
                "normalized_loss": ss[valid].mean() / scale**2,
                "mean_depth_obs_mm_h": np.mean(y[use]) if use.any() else np.nan,
                "mean_depth_sim_mm_h": np.mean(z[use]) if use.any() else np.nan,
                "obs_volume_pct": 100 * y[use].sum() / y[valid].sum(),
            }
        )
    return result


def by_date(evaluations, folds, passes=PASS_COUNTS):
    """Calculate omission effects from [checkpoint, station, fold, metric]."""
    a = np.asarray(evaluations)
    assert a.shape == (len(passes), 41, len(folds), 3)
    nse, bias, loss = np.moveaxis(a, -1, 0)
    eligible = np.isfinite(nse) & np.isfinite(bias) & np.isfinite(loss)
    assert (eligible == eligible[[0]]).all()
    n = eligible[0].sum(axis=0)
    rate = ((nse >= 0.5) & (abs(bias) <= 25)).sum(axis=1) / n
    values = {
        "loss": np.nanmean(loss, axis=1).T,
        "pass_rate": rate.T,
        "median_nse": np.nanmedian(nse, axis=1).T,
        "median_abs_bias": np.nanmedian(abs(bias), axis=1).T,
        "mean_nnse": np.nanmean(1 / (2 - nse), axis=1).T,
    }
    out = folds[["type"]].copy()
    out["start"] = VALIDATION + pd.to_timedelta(folds.lo, unit="h")
    out["stop_exclusive"] = VALIDATION + pd.to_timedelta(folds.hi, unit="h")
    out["gauges"] = n
    counts = np.array(passes)
    out["paired_choice"] = counts[winners(values)]
    out["loss_choice"] = counts[values["loss"].argmin(axis=1)]
    out["nnse_choice"] = counts[values["mean_nnse"].argmax(axis=1)]
    for j, stage in enumerate(counts):
        for key, v in values.items():
            out[f"{key}_{stage}"] = v[:, j]
    out["loss_162_minus_72"] = out.loss_162 - out.loss_72
    out["paired_improvement"] = out.pass_rate_162 - out.pass_rate_72
    return out


def paired_omissions(stations, folds):
    """Use archived pass 72 predictions as an independent check on the replay."""
    saved = pd.read_csv(
        RUN / "epoch-001/validation_predictions.csv",
        parse_dates=["time"],
        float_precision="round_trip",
        index_col="location_id",
    )
    assert set(saved.index) == set(stations.location)
    archived, replayed = [], []
    for station in stations.itertuples():
        df = read(station, 3, "routed")
        replayed.append(scoring(df, folds))
        q = saved.loc[station.location]
        assert pd.DatetimeIndex(q.time).equals(TIMES)
        np.testing.assert_allclose(q.observed_m3s, df.obs[VAL], atol=1e-10)
        df.loc[VAL, "pred"] = q.predicted_m3s.to_numpy() * 3.6 / station.area_km2
        archived.append(scoring(df, folds))
    pair = by_date([archived, replayed], folds, passes=(72, 162))
    assert pair.gauges.min() == 41
    write(pair, "omission_pair.csv")
    return pair


def compact(frame):
    rows = []
    for kind, data in frame.groupby("type"):
        for metric in ("loss", "paired", "nnse"):
            pick = data[f"{metric}_choice"]
            rows.append(
                {
                    "omission": kind,
                    "ranking": metric,
                    "folds": len(data),
                    "min_gauges": data.gauges.min(),
                    **{
                        f"select_{count}": int((pick == count).sum())
                        for count in PASSES.values()
                    },
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct-only", action="store_true")
    args = parser.parse_args()
    modes = ["direct"] if args.direct_only else ["direct", "routed"]
    dest = TMP if args.direct_only else HERE
    stations = table("sources.csv")
    rain = []
    flags = {}
    for g in stations.gauge:
        records, flags[g] = rolling_rain(g)
        rain.extend(records)
    write(rain, "rain_extremes.csv")
    folds = windows()
    impacts = []
    time_rows = []
    choices = []
    for mode in modes:
        evaluations = []
        for epoch, count in PASSES.items():
            checks = []
            for station in stations.itertuples():
                df = read(station, epoch, mode)
                checks.append(scoring(df, folds))
                for row in shifts(df, flags[station.gauge]):
                    impacts.append(
                        {
                            "mode": mode,
                            "pass_count": count,
                            "gauge": station.gauge,
                            **row,
                        }
                    )
            evaluations.append(checks)
        bytime = by_date(evaluations, folds).assign(mode=mode)
        if mode == "routed":
            pair = paired_omissions(stations, folds)
            reference = (
                table("selection_folds.csv")
                .query("sample=='all'")
                .set_index("pass_count")
            )
            for count in PASSES.values():
                for key in (
                    "pass_rate",
                    "median_nse",
                    "median_abs_bias",
                    "mean_nnse",
                    "loss",
                ):
                    np.testing.assert_allclose(
                        reference.loc[count, key], bytime.loc[0, f"{key}_{count}"]
                    )
                    if count in (72, 162):
                        col = f"{key}_{count}"
                        np.testing.assert_allclose(pair[col], bytime[col], atol=1e-8)
        time_rows.append(bytime)
        choices.append(compact(bytime).assign(mode=mode))
    blocks = pd.concat(time_rows, ignore_index=True)
    blocks.to_csv(TMP / "all_omissions.csv", index=False, float_format="%.11g")
    # Keep only weeks reversing the loss ranking or simultaneous success ranking.
    change = np.zeros(len(blocks), dtype=bool)
    for metric in ("loss", "paired", "nnse"):
        name = f"{metric}_choice"
        change |= blocks[name] != blocks.groupby("mode")[name].transform("first")
    blocks = blocks[(blocks.type != "week") | change]
    selection = pd.concat(choices, ignore_index=True)
    d = pd.DataFrame(impacts)
    summary = (
        d.groupby(["mode", "pass_count", "weather"])
        .agg(
            affected=("record_hours", lambda x: int((x > 0).sum())),
            mean_hours_pct=("hours_pct", "mean"),
            mean_sse_pct=("sse_pct", "mean"),
            mean_loss_contribution=("loss_contribution", "mean"),
            mean_loss=("normalized_loss", "mean"),
            mean_observed_volume_pct=("obs_volume_pct", "mean"),
        )
        .reset_index()
    )
    summary["loss_pct"] = 100 * summary.mean_loss_contribution / summary.mean_loss
    d.to_csv(TMP / "weather_effects.csv", index=False, float_format="%.11g")
    for label, data in [
        ("weather_effects_summary", summary),
        ("omission_changes", blocks),
        ("omission_summary", selection),
    ]:
        data.to_csv(dest / f"{label}.csv", index=False, float_format="%.11g")
    print(selection.to_string(index=False))
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
