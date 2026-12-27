"""Verify the 14 coastal networks through September 2023, using CPU only.

From the repository root, run with the NGIAB preparation environment and
PyArrow. The optional uv overlay keeps the preparation environment unchanged.

    export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
    uv run --no-project --python runs/carmel/prep-env/bin/python --with pyarrow==25.0.1 -- python analysis/coastal_inputs.py

The local data roots hold the case files, native NOAA AORC Zarr chunks and
USGS daily discharge Parquet files. No model or predictions are loaded.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import zarr
from netCDF4 import Dataset

from neuralngen.distributed.fabric import load_network

DATA = Path("/data/ngen")
DAILY = Path("/data/usgs_raw_daily/stations")
OUT = (
    Path(__file__).resolve().parents[1]
    / "development_logs_and_review/verification/coastal/inputs"
)
# Freeze the scope independently of any later additions to the training plan.
CASES = (
    "carmel",
    "arroyo_seco",
    "11111500",
    "11114495",
    "11120000",
    "11128250",
    "11148900",
    "11151300",
    "11152000",
    "11159200",
    "11160500",
    "11141280",
    "11132500",
    "11143000",
)
START, SPLIT, STOP = pd.to_datetime(["2018-10-01", "2022-10-01", "2023-10-01"])
HOUR = pd.Timedelta(hours=1)
TIMES = pd.date_range(START, STOP, freq=HOUR, inclusive="left")
WARMUP = 720
RAIN, TEMP = "APCP_surface", "TMP_2maboveground"


def weather(path, net):
    """Read only the requested interval and order fields by network divide ID."""
    hours = slice(WARMUP, WARMUP + len(TIMES))
    with Dataset(path) as ds:
        if not pd.to_datetime(ds["Time"][hours], unit="s").equals(TIMES):
            raise ValueError(f"Unexpected UTC time axis in {path}")
        ids = pd.Index(ds["ids"][:])
        rows = ids.get_indexer(net.divide_ids)
        if len(ids) != len(net.divide_ids) or (rows < 0).any():
            raise ValueError(f"Divide IDs differ in {path}")
        blocks = [ds[field][:, hours][rows] for field in (RAIN, TEMP)]
        if any(np.ma.is_masked(b) or not np.isfinite(b).all() for b in blocks):
            raise ValueError(f"Missing weather in {path}")
        return tuple(np.asarray(b) for b in blocks)


def pixel_weights(frame, src):
    """Intersect geographic polygons with cells centered at native grid points."""
    west, south, east, north = frame.total_bounds
    x, y = src.longitude[:], src.latitude[:]
    dx, dy = x[1] - x[0], y[1] - y[0]
    ix = slice(x.searchsorted(west) - 1, x.searchsorted(east) + 1)
    iy = slice(y.searchsorted(south) - 1, y.searchsorted(north) + 1)
    lon, lat = np.meshgrid(x[ix], y[iy])
    lon, lat = lon.ravel(), lat.ravel()
    cells = shapely.box(lon - dx / 2, lat - dy / 2, lon + dx / 2, lat + dy / 2)
    tree = shapely.STRtree(cells)
    weights = []
    for polygon in frame.geometry:
        columns = tree.query(polygon)
        areas = shapely.area(shapely.intersection(polygon, cells[columns]))
        if not np.isclose(areas.sum(), polygon.area, rtol=1e-6, atol=1e-12):
            raise ValueError("Incomplete native AORC polygon coverage")
        weights.append((columns, areas / areas.sum()))
    return iy, ix, weights


def native_means(src, field, time, grid):
    iy, ix, weights = grid
    variable = src[field]
    data = variable[time, iy, ix].ravel()
    if not np.isfinite(data).all() or (data == variable.attrs["_FillValue"]).any():
        raise ValueError(f"Missing native AORC {field}")
    values = data.astype(float) * variable.attrs["scale_factor"]
    return np.array([values[cells] @ weight for cells, weight in weights])


def peaks(site, net, fabric, cache, rain, temp):
    """Recompute each water year's largest basin rainfall hour from native cells."""
    frame = gpd.read_file(fabric, layer="divides").set_index("divide_id")
    frame = frame.loc[list(net.divide_ids)].to_crs(4326)
    mean = np.average(rain, axis=0, weights=net.area_km2)
    for year in range(START.year + 1, STOP.year + 1):
        first = pd.Timestamp(year - 1, 10, 1)
        end = pd.Timestamp(year, 10, 1)
        positions = np.flatnonzero((TIMES >= first) & (TIMES < end))
        k = positions[mean[positions].argmax()]
        t = TIMES[k]
        if t + HOUR >= STOP:
            raise ValueError(f"{site} peak precipitation endpoint outside the audit")
        src = zarr.open_consolidated(cache / f"{t.year}.zarr", mode="r")
        pos = (t - pd.Timestamp(t.year, 1, 1)) // HOUR
        # Precipitation is accumulated over the hour ending at t+1. Air
        # temperature is sampled at t. Both model inputs carry label t.
        if not pd.to_datetime(src.time[pos : pos + 2], unit="s").equals(
            TIMES[k : k + 2]
        ):
            raise ValueError(f"Native clock mismatch at {t}")
        grid = pixel_weights(frame, src)
        p = native_means(src, RAIN, pos + 1, grid)
        kelvin = native_means(src, TEMP, pos, grid)
        rain_error = np.max(abs(rain[:, k] - p))
        temp_error = np.max(abs(temp[:, k] - kelvin))
        if max(rain_error, temp_error) > 1e-5:
            raise ValueError(f"{site} native AORC mismatch at {t}")
        yield {
            "site": site,
            "water_year": year,
            "hour_utc": t,
            "divides": len(net),
            "prepared_mm": mean[k],
            "native_mm": np.average(p, weights=net.area_km2),
            "max_abs_divide_rain_err_mm": rain_error,
            "max_abs_divide_temp_err_k": temp_error,
        }


def upstream_areas(net, location):
    """Include all upstream divides of the specified reach or incoming nexus faces."""
    selected = np.array(
        [r == location or n == location for r, n in zip(net.reach_ids, net.nexus_ids)]
    )
    for i in reversed(range(len(net))):
        if net.downstream[i] >= 0:
            selected[i] |= selected[net.downstream[i]]
    if not selected.any():
        raise ValueError(f"Unknown gauge location {location}")
    return np.asarray(net.area_km2) * selected


def daily_means(gauge, days):
    """Read all approved mean daily discharges, including qualified values."""
    data = pq.read_table(
        DAILY / f"USGS-{gauge}.parquet",
        columns=["time", "value", "qualifier", "unit_of_measure"],
        filters=[
            ("monitoring_location_id", "=", f"USGS-{gauge}"),
            ("time", ">=", days[0].date()),
            ("time", "<=", days[-1].date()),
            ("parameter_code", "=", "00060"),
            ("statistic_id", "=", "00003"),
            ("approval_status", "=", "Approved"),
        ],
    ).to_pandas()
    data.index = pd.to_datetime(data.time)
    data = data.reindex(days)
    flow = pd.to_numeric(data.value, errors="coerce") * 0.3048**3
    if (
        not (data.unit_of_measure == "ft^3/s").all()
        or not np.isfinite(flow).all()
        or (flow < 0).any()
    ):
        raise ValueError(f"{gauge} missing or invalid daily observations")
    return flow, data.qualifier.isna()


def summarize(gauge, phase, hours, area):
    """Use full Pacific standard days contained in one UTC split.

    Retained volume sums only available hourly observations and divides by
    the volume from all approved daily means, including estimated days.
    The paired check narrows both series to days with 24 usable hours and
    an approved daily mean with no qualifier. Hourly gaps are never imputed.
    """
    local = hours.copy()
    local.index -= 8 * HOUR
    grouped = local.resample("D")
    day = grouped.agg(rain=("p", "sum"), observed=("q", "sum"), valid=("q", "count"))
    day = day[grouped.size() == 24]
    daily, unqualified = daily_means(gauge, day.index)
    paired = unqualified & (day.valid == 24)
    checked = day.loc[paired, "observed"] / 24
    high = daily > daily.quantile(0.95)
    peak = daily.idxmax()
    # Daily mean m³/s times 86,400 s/day, expressed as mm over km².
    runoff = daily.sum() * 86.4 / area
    return {
        "gauge": gauge,
        "phase": phase,
        "days": len(day),
        "rain_mm": day.rain.sum(),
        "runoff_mm": runoff,
        "ratio": runoff / day.rain.sum(),
        "coverage_pct": 100 * day.valid.sum() / (24 * len(day)),
        "valid_hour_volume_pct": 100 * day.observed.sum() / (24 * daily.sum()),
        "qualified_daily_means": (~unqualified).sum(),
        "full_days": paired.sum(),
        "daily_r": checked.corr(daily[paired]),
        "volume_check_pct": 100 * (checked.sum() / daily[paired].sum() - 1),
        "peak_day": peak,
        "peak_day_h": day.at[peak, "valid"],
        "p95_day_coverage_pct": 100 * day.loc[high, "valid"].sum() / (24 * high.sum()),
    }


def discharges(site, folder, cfg, net, rain):
    gauges = (
        {"11143200": "nex-3326496", "11143250": cfg["outlet"]}
        if site == "carmel"
        else {"11098000" if site == "arroyo_seco" else site: cfg["outlet"]}
    )
    obs = pd.read_csv(
        folder / cfg["observations"],
        skiprows=range(1, WARMUP * len(gauges) + 1),
        nrows=len(TIMES) * len(gauges),
    )
    obs.index = pd.to_datetime(obs.time, utc=True).dt.tz_localize(None)
    for gauge, location in gauges.items():
        flow = obs.loc[obs.location_id == location, "discharge_m3s"]
        if (
            not flow.index.equals(TIMES)
            or (flow.dropna() < 0).any()
            or np.isinf(flow).any()
        ):
            raise ValueError(f"{gauge} invalid observation grid")
        area = upstream_areas(net, location)
        data = pd.DataFrame(
            {"p": np.average(rain, axis=0, weights=area), "q": flow}, index=TIMES
        )
        yield summarize(gauge, "fit", data[data.index < SPLIT], area.sum())
        yield summarize(gauge, "validation", data[data.index >= SPLIT], area.sum())


def main():
    storms, flows = [], []
    for site in CASES:
        root = (DATA / "coastal" if site.isdecimal() else DATA) / site
        cache = (root.parent if site.isdecimal() else root) / "aorc"
        folder = root / "inputs"
        cfg = json.loads((folder / "case.json").read_text())
        bounds = [cfg[key] for key in ("train_start", "validation_start", "test_start")]
        if list(pd.to_datetime(bounds)) != [START, SPLIT, STOP]:
            raise ValueError(f"Unexpected split for {site}")
        fabric = folder / cfg["fabric"]
        net = load_network(fabric, outlet=cfg["outlet"])
        rain, temp = weather(folder / cfg["forcings"], net)
        raw_p, raw_t = weather(folder / "aorc_hour_ending.nc", net)
        # The final endpoint falls outside the audited period.
        if not np.array_equal(rain[:, :-1], raw_p[:, 1:]) or not np.array_equal(
            temp, raw_t
        ):
            raise ValueError(f"{site} prepared timing mismatch")
        storms.extend(peaks(site, net, fabric, cache, rain, temp))
        flows.extend(discharges(site, folder, cfg, net, rain))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(storms).to_csv(OUT / "aorc_peaks.csv", index=False)
    pd.DataFrame(flows).to_csv(OUT / "usgs_daily.csv", index=False)


if __name__ == "__main__":
    main()
