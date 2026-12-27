"""Independent text and NetCDF proof of weather identity, cadence and placement."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from ruamel.yaml import YAML
from source_data import (
    CAMELS,
    CLOCK,
    RUN,
    STOP,
    TMP,
    TRAIN,
    VALIDATION,
    series,
    sources,
    table,
    write,
)

TIMES = CLOCK[CLOCK >= TRAIN]
LABELS = TIMES.strftime("%Y-%m-%d %H:%M:%S").tolist()
FOLDER = CAMELS / "hourly"
CDF = FOLDER / "usgs-streamflow-nldas_hourly.nc"


def csv_pair(path, columns):
    """Check timestamps in native row order. No joins, gaps or numerical filling."""
    result = np.empty((len(TIMES), 2))
    n = 0
    with path.open() as f:
        cols = next(csv.reader([next(f)]))
        assert cols[0] in ("date", "time")
        indices = [cols.index(c) for c in columns]
        for line in f:
            if line[:19] < LABELS[0]:
                continue
            if line[:19] >= str(STOP):
                break
            row = next(csv.reader([line]))
            assert len(row) == len(cols) and row[0] == LABELS[n]
            result[n] = [float(row[j]) for j in indices]
            n += 1
    assert n == len(TIMES) and np.isfinite(result).all()
    assert result[:, 0].min() >= 0
    return result


def compare_weights(x, terrain):
    """Pooled weather moments when each station carries a different weight."""
    rows = []
    for label, weights in [
        ("divides", terrain.divides.to_numpy()),
        ("area", terrain.area_km2.to_numpy()),
        ("gauge", np.ones(len(terrain))),
    ]:
        w = weights / weights.sum()
        center = w @ x.mean(axis=1)
        spread = np.sqrt(w @ ((x - center) ** 2).mean(axis=1))
        rows.append(
            {
                "weights": label,
                "stations": len(terrain),
                "hours": x.shape[1],
                "top_five_pct": 100 * np.sort(w)[-5:].sum(),
                "inverse_concentration": 1 / (w @ w),
                "rain_mmh": center[0],
                "rain_sd_mmh": spread[0],
                "temperature_c": center[1] - 273.15,
                "temperature_sd_c": spread[1],
            }
        )
    write(rows, "weather_weighting.csv")


def native():
    study = sources()
    data = {}
    audit = []
    with Dataset(CDF) as nc:
        nc.set_auto_maskandscale(False)
        ids = nc.variables["basin"][:].tolist()
        assert len(ids) == len(set(ids))
        stamps = nc.variables["date"]
        start = pd.Timestamp(stamps.units.removeprefix("hours since "))
        idx = int((TRAIN - start) / pd.Timedelta(hours=1))
        cut = slice(idx, idx + len(TIMES))
        verify = start + pd.to_timedelta(stamps[cut], unit="h")
        assert verify.equals(TIMES)
        for gauge, (_, metadata) in study.items():
            print("Original files", gauge, flush=True)
            path = (
                FOLDER / f"aorc_hourly_1980_2024/{gauge}_1980_to_2024_agg_rounded.csv"
            )
            assert path == Path(metadata["camels_hourly"]["forcing_file"])
            a = csv_pair(path, ["APCP_surface", "TMP_2maboveground"])
            df = series(gauge).loc[TRAIN:]
            np.testing.assert_array_equal(a, df[["p", "t"]])
            with np.load(TMP.parent / f"regional_v11/e3/{gauge}_local.npz") as state:
                np.testing.assert_array_equal(state["weather"][-len(TIMES) :], a)
                assert state["signature"].item() == metadata["case_signature"]
            item = {
                "gauge": gauge,
                "raw_hours": len(a),
                "aorc_equal_to_fit_cache": True,
                "nldas_csv": False,
                "nldas_netcdf": gauge in ids,
            }
            path = FOLDER / f"nldas_hourly/{gauge}_hourly_nldas.csv"
            if path.is_file():
                n = csv_pair(path, ["total_precipitation", "temperature"])
                item["nldas_csv"] = True
                with np.load(TMP / f"{gauge}_references.npz") as inputs:
                    np.testing.assert_array_equal(
                        inputs["nldas"][-len(TIMES) :], n[:, 0]
                    )
                if gauge in ids:
                    k = ids.index(gauge)
                    for col, label in enumerate(["total_precipitation", "temperature"]):
                        native = nc.variables[label][k, cut]
                        diff = native != n[:, col].astype(np.float32)
                        item[label + "_different_float32"] = int(diff.sum())
                        item[label + "_max_csv_diff"] = np.nanmax(
                            np.abs(n[:, col] - native)
                        )
                    header = metadata["camels_hourly"]["normalization_area_m2"]
                    obs = nc.variables["qobs_mm_per_hour"][k, cut].astype(float)
                    obs[obs < 0] = np.nan
                    target = df.obs.to_numpy() * 3_600_000 / header
                    common = np.isfinite(obs) & np.isfinite(target)
                    item["paired_flow_hours"] = common.sum()
                    item["flow_mask_diff"] = np.count_nonzero(
                        np.isfinite(obs) != np.isfinite(target)
                    )
                    item["flow_max_error_mmh"] = np.max(
                        abs(obs[common] - target[common])
                    )
                n[:, 1] += 273.15
                item["p_diff_hours_fit"] = int(
                    np.sum(n[TIMES < VALIDATION, 0] != a[TIMES < VALIDATION, 0])
                )
                item["p_diff_hours_validation"] = int(
                    np.sum(n[TIMES >= VALIDATION, 0] != a[TIMES >= VALIDATION, 0])
                )
            else:
                n = np.full_like(a, np.nan)
            with np.load(TMP / f"{gauge}_references.npz") as inputs:
                other = inputs["other"][-len(TIMES) :]
            data[gauge] = np.column_stack((a, n, other))
            audit.append(item)
    write(audit, "provenance.csv")
    terrain = table("sources.csv").set_index("gauge").loc[list(data)]
    matrix = np.stack(list(data.values()))
    x = matrix[:, TIMES < VALIDATION, :2]
    compare_weights(x, terrain)
    mean = np.average(x.mean(axis=1), weights=terrain.divides, axis=0)
    sd = np.sqrt(
        np.average(((x - mean) ** 2).mean(axis=1), weights=terrain.divides, axis=0)
    )
    out = []
    for epoch in (1, 2, 3):
        scaler = RUN / f"epoch-{epoch:03d}/train_data/train_data_scaler.yml"
        config = YAML(typ="safe").load(scaler)
        for name, moments in [("center", mean), ("scale", sd)]:
            saved = config[f"xarray_feature_{name}"]["data_vars"]
            for j, key in enumerate(("APCP_surface", "TMP_2maboveground")):
                value = saved[key]["data"]
                np.testing.assert_allclose(moments[j], value, rtol=2e-12)
                out.append(
                    {
                        "epoch": epoch,
                        "field": key,
                        "statistic": name,
                        "recovered": moments[j],
                        "recorded": value,
                        "difference": moments[j] - value,
                    }
                )
    write(out, "weather_scalers.csv")
    np.savez(TMP / "archive_matrix.npz", gauges=list(data), values=matrix)
    return np.array(list(data)), matrix


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def forecast_stats(p, t):
    assert len(p) % 24 == 0
    rain = p.reshape(-1, 24)
    temp = t.reshape(-1, 24)
    duplicate = np.all(rain[1:] == rain[:-1], axis=1) & (rain[1:].sum(axis=1) > 0)
    return {
        "p_mm": p.sum(),
        "p_sd": p.std(),
        "wet_pct": 100 * np.mean(p > 0),
        "p_peak": p.max(),
        "p99": np.quantile(p, 0.99),
        "p99_positive": np.quantile(p[p > 0], 0.99),
        "above5": int((p > 5).sum()),
        "temp_c": t.mean() - 273.15,
        "p_dry_max_h": longest(p == 0),
        "p_constant_wet_max_h": longest((p[1:] > 0) & (p[1:] == p[:-1])) + 1,
        "t_constant_max_h": longest(t[1:] == t[:-1]) + 1,
        "repeated_wet_days": int(duplicate.sum()),
        "repeated_temp_days": int(np.all(temp[1:] == temp[:-1], axis=1).sum()),
        "copied_wet_and_temp_days": int(
            (duplicate & np.all(temp[1:] == temp[:-1], axis=1)).sum()
        ),
        "days_t_range_lt01": int((np.ptp(temp, axis=1) < 0.1).sum()),
    }


def normalized(matrix):
    x = matrix - matrix.mean(axis=1, keepdims=True)
    norm = np.sqrt((x * x).sum(axis=1, keepdims=True))
    return np.divide(x, norm, out=np.full_like(x, np.nan), where=norm > 0)


def station_match(gauges, matrix):
    rows = []
    wy = TIMES.year + (TIMES.month >= 10)
    for year in sorted(set(wy)):
        idx = wy == year
        for i, g in enumerate(gauges):
            for tag, j in [("aorc", 0), ("nldas", 2)]:
                m = matrix[i, idx, j : j + 2]
                if not np.isfinite(m).all():
                    continue
                rows.append(
                    {
                        "gauge": g,
                        "wy": year,
                        "archive": tag,
                        "hours": len(m),
                        **forecast_stats(*m.T),
                    }
                )
    write(rows, "weather_years.csv")
    rows = []
    for year in sorted(set(wy)):
        idx = wy == year
        for variant, k in [("nldas_p", 2), ("nldas_t_change", 3), ("other_aorc_p", 4)]:
            times = idx.copy()
            if k == 4:
                times &= TIMES >= "2010-01-01"
            if times.sum() == 0:
                continue
            valid = np.isfinite(matrix[:, times, k]).all(axis=1)
            ref = matrix[:, times, 1 if k == 3 else 0]
            alt = matrix[valid][:, times, k]
            if k == 3:
                ref, alt = np.diff(ref), np.diff(alt)
            for h in [1] if k == 3 else [1, 24, 168]:
                n = ref.shape[1] // h
                a = ref[:, : n * h].reshape(len(ref), n, h).sum(axis=2)
                b = alt[:, : n * h].reshape(len(alt), n, h).sum(axis=2)
                correlation = normalized(a) @ normalized(b).T
                for j, i in enumerate(np.flatnonzero(valid)):
                    ranked = correlation[:, j]
                    rank = 1 + int((ranked > ranked[i]).sum())
                    best = np.nanargmax(ranked)
                    rows.append(
                        {
                            "gauge": gauges[i],
                            "wy": year,
                            "archive": variant,
                            "aggregation_h": h,
                            "hours": times.sum(),
                            "same_r": ranked[i],
                            "same_rank": rank,
                            "best_gauge": gauges[best],
                            "best_r": ranked[best],
                        }
                    )
    write(rows, "station_alignment.csv")


def month_alignment(matrix):
    results = []
    ymon = TIMES.to_period("M")
    for month in ymon.unique():
        idx = ymon == month
        for alias, k in [("nldas", 2), ("other_aorc", 4)]:
            valid = np.isfinite(matrix[:, idx, k]).all(axis=1)
            if not valid.any():
                continue
            x = matrix[valid][:, idx, 0]
            y = matrix[valid][:, idx, k]
            a = normalized(x[:, 24:-24])
            corr = {}
            for lag in (-24, -1, 0, 1, 24):
                b = normalized(y[:, 24 + lag : y.shape[1] - 24 + lag])
                corr[lag] = np.sum(a * b, axis=1)
            rank = np.stack(list(corr.values()))
            # Compare the same stations at every lag, including negative correlations.
            defined = np.isfinite(rank).all(axis=0)
            results.append(
                {
                    "month": str(month),
                    "archive": alias,
                    "stations": len(x),
                    "hours": idx.sum(),
                    "same_r": np.median(corr[0][defined]),
                    "r_m24": np.median(corr[-24][defined]),
                    "r_p24": np.median(corr[24][defined]),
                    "r_m1": np.median(corr[-1][defined]),
                    "r_p1": np.median(corr[1][defined]),
                    "defined": int(defined.sum()),
                    "zero_best": int(
                        (rank.max(axis=0)[defined] == corr[0][defined]).sum()
                    ),
                    "p_total_ratio": x.sum() / y.sum(),
                    "p_sd_ratio": x.std() / y.std(),
                }
            )
    write(results, "weather_months.csv")


def spatial_agreement(gauges, matrix):
    """Compare the same two AORC series across basin size and time support."""

    def rank_correlation(rows, field):
        return rows.area_km2.rank().corr(rows[field].rank())

    a = table("sources.csv").set_index("gauge").loc[gauges, ["area_km2"]]
    huc = table("selection_by_station.csv").set_index("gauge").loc[gauges, "huc_02"]
    a["area_group"] = pd.qcut(a.area_km2, 3, labels=["small", "middle", "large"])
    stations, summaries, ranks = [], [], []
    wy = TIMES.year + (TIMES.month >= 10)
    for year in (2011, 2012):
        original, other = matrix[:, wy == year, 0], matrix[:, wy == year, 4]
        assert np.isfinite(original + other).all()
        for hours in (1, 24, 168):
            stop = original.shape[1] // hours * hours
            x, y = [
                p[:, :stop].reshape(len(a), -1, hours).sum(axis=2)
                for p in (original, other)
            ]
            metrics = pd.DataFrame(
                {
                    "r": (normalized(x) * normalized(y)).sum(axis=1),
                    "sd_ratio": x.std(axis=1) / y.std(axis=1),
                    "total_ratio": x.sum(axis=1) / y.sum(axis=1),
                    "wet_count_ratio": (x > 0).sum(axis=1) / (y > 0).sum(axis=1),
                },
                index=a.index,
            )
            z = a.join(metrics)
            assert np.isfinite(metrics.to_numpy()).all()
            key = {"wy": year, "support_h": hours, "blocks": x.shape[1]}
            stations.append(z.reset_index().assign(**key))
            for group, f in z.groupby("area_group", observed=True):
                summaries.append(
                    {
                        **key,
                        "area_group": group,
                        "gauges": len(f),
                        **f.median(numeric_only=True).to_dict(),
                    }
                )
            for col in metrics:
                omitted = [
                    rank_correlation(z[huc != region], col) for region in huc.unique()
                ]
                ranks.append(
                    {
                        **key,
                        "metric": col,
                        "spearman_area": rank_correlation(z, col),
                        "omit_huc2_min": min(omitted),
                        "omit_huc2_max": max(omitted),
                    }
                )
    write(pd.concat(stations), "aorc_by_area.csv")
    write(summaries, "aorc_size_summary.csv")
    write(ranks, "aorc_area_ranks.csv")


if __name__ == "__main__":
    gauges, values = native()
    station_match(gauges, values)
    month_alignment(values)
    spatial_agreement(gauges, values)
