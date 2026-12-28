"""Collect and audit the regional USGS list using the coastal NGIAB workflow.

Run with the Carmel preparation environment. Each outlet and split is fixed
before fitting. Raw data persist across retries. Each case is published only
after the production reader and coastal geometry checks succeed.
"""

import argparse
import hashlib
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import carmel_observations
import geopandas as gpd
import numpy as np
import pandas as pd
from check_coastal_geometry import AREA_TOL_M2, check_case
from prepare_carmel import START, STOP, Basin, prepare

from neuralngen.distributed.attributes import NGIAB_V22

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/ngiab_regional/stations.csv"
DATA = Path("/data/ngen")
START_DATES = {
    "train_start": "2018-10-01",
    "validation_start": "2022-10-01",
    "test_start": "2023-10-01",
}
BOUNDARIES = [
    (pd.Timestamp(day) - START) // pd.Timedelta(hours=1)
    for day in [*START_DATES.values(), STOP]
]
PERIODS = tuple(slice(a, b) for a, b in zip(BOUNDARIES, BOUNDARIES[1:]))


def stations(path=REGISTRY):
    rows = pd.read_csv(path, dtype={"gauge": str, "huc_02": str}).set_index(
        "gauge", verify_integrity=True
    )
    if rows.empty or any(
        not isinstance(g, str) or not re.fullmatch("[0-9]{8}", g) for g in rows.index
    ):
        raise ValueError("Expected eight-digit USGS station IDs")
    if not rows.role.isin(["train", "reserve"]).all():
        raise ValueError("Unknown station role")
    if not (
        rows.usgs_mi2.gt(0)
        & (rows.area_km2.div(rows.usgs_mi2 * 1.609344**2) - 1).abs().le(0.05)
    ).all():
        raise ValueError("Check the registered USGS drainage areas")
    points = gpd.points_from_xy(rows.longitude, rows.latitude, crs=4326)
    return gpd.GeoDataFrame(rows.assign(supplemental=False), geometry=points).to_crs(
        5070
    )


def observations(root, station, *, fetch=False):
    path = root / "observations.csv"
    info = root / "observations.json"
    if fetch and not path.exists() and not info.exists():
        carmel_observations.prepare(
            root, START.date(), STOP.date(), gauges={station.name: station.outlet}
        )
    report = json.loads(info.read_text())
    if (
        report.get("start_utc") != str(START.date())
        or report.get("stop_exclusive_utc") != str(STOP.date())
        or report.get("parameter_code") != "00060"
        or report.get("output_units") != "m^3/s"
        or set(report["gauges"]) != {station.name}
        or report["gauges"][station.name]["location_id"] != station.outlet
        or report["csv_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError(f"Unexpected or altered observation record at {station.name}")
    df = pd.read_csv(path)
    clock = pd.date_range(START, STOP, freq="h", inclusive="left", tz="UTC")
    if (
        not pd.DatetimeIndex(pd.to_datetime(df.time, utc=True)).equals(clock)
        or not df.location_id.eq(station.outlet).all()
    ):
        raise ValueError(f"Unexpected timestamp or outlet for {station.name}")
    valid = df.discharge_m3s.dropna()
    if not (np.isfinite(valid) & valid.ge(0)).all():
        raise ValueError(f"Invalid discharge at {station.name}")
    for cut in PERIODS:
        q = df.discharge_m3s.iloc[cut]
        if q.notna().mean() < 0.8 or q.nunique() < 2:
            raise ValueError(f"Insufficient discharge record at {station.name}")
    return path, info


def validate_inputs(case, station):
    """Check the recipe and every aligned value against its archived source."""
    from netCDF4 import Dataset

    expected = {
        "fabric": f"{station.name}.gpkg",
        "outlet": station.outlet,
        "mapping": NGIAB_V22,
        "forcings": "forcings.nc",
        "observations": "../observations.csv",
        **START_DATES,
    }
    if json.loads(case.read_text()) != expected:
        raise ValueError(f"Unexpected case configuration at {station.name}")
    seconds = (
        pd.date_range(START, STOP, freq="h")
        .to_numpy(dtype="datetime64[s]")
        .astype(np.int64)
    )
    with Dataset(case.parent / "aorc_hour_ending.nc") as raw, Dataset(
        case.parent / "forcings.nc"
    ) as aligned:
        if (
            getattr(aligned, "neuralngen_interval", "") != "UTC hour start"
            or len(raw["ids"]) != station.divides
            or not np.array_equal(raw["ids"][:], aligned["ids"][:])
        ):
            raise ValueError(f"Unexpected weather metadata at {station.name}")
        for ds, stamps in ((raw, seconds), (aligned, seconds[:-1])):
            clock = ds["Time"]
            if getattr(
                clock, "units", ""
            ) != "seconds since 1970-01-01 00:00:00" or not np.array_equal(
                clock[:], stamps
            ):
                raise ValueError(f"Unexpected weather clock at {station.name}")
        for name, hours in (
            ("APCP_surface", slice(1, None)),
            ("TMP_2maboveground", slice(None, -1)),
        ):
            original = raw[name][:, hours]
            converted = aligned[name][:]
            if (
                np.ma.is_masked(original)
                or np.ma.is_masked(converted)
                or not np.array_equal(original, converted)
            ):
                raise ValueError(f"Misaligned {name} at {station.name}")


def stage_weather(data, station):
    """Allow NOAA subsetting to finish during USGS API cooldowns."""
    base = data / "regional"
    root = base / station.name
    if (root / "inputs").exists():
        raise FileExistsError(root / "inputs")
    pending = root / ".pending"
    case = pending / "inputs/case.json"
    if not case.is_file():
        basin = Basin(
            station.name, station.outlet, int(station.divides), float(station.area_km2)
        )
        case = prepare(
            data / "hydrofabric/conus_nextgen.gpkg",
            pending,
            basin=basin,
            weather_cache=base / "aorc",
        )
    return case


def collect(data, station, obs):
    root = data / "regional" / station.name
    target = root / "inputs"
    case = stage_weather(data, station)
    stage = case.parent.parent
    # Match the final relative paths for the production reader. Preserve the
    # downloaded observations and staged weather if any check fails.
    with ExitStack() as links:
        for path in obs:
            link = stage / path.name
            if not (link.is_symlink() and link.resolve() == path.resolve()):
                link.symlink_to(path.resolve())
            links.callback(link.unlink)
        validate_inputs(case, station)
        report, _, _ = check_case(case, station)
    case.parent.rename(target)
    stage.rmdir()
    return report


def existing_ids(data):
    """Protect the existing OWP inventory and previously published NGIAB networks."""
    cases = list(data.glob("coastal/*/inputs/case.json"))
    cases.extend(data.glob("*/inputs/case.json"))
    paths = list(data.glob("owp_snow/*/network.sqlite"))
    paths.extend(case.parent / json.loads(case.read_text())["fabric"] for case in cases)
    used = set()
    for path in paths:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for row in db.execute("SELECT divide_id, id, toid FROM flowpaths"):
                used.update(row)
    return used


def verify(data, registry):
    """Publish the inventory and manifest only for a complete, disjoint set."""
    folder = data / "regional"
    used = existing_ids(data)
    footprints = {}
    rows = []
    plan = {"train": {}, "reserve": {}}
    for gauge, station in registry.iterrows():
        root = folder / gauge
        case = root / "inputs/case.json"
        observations(root, station)
        validate_inputs(case, station)
        result, ids, geom = check_case(case, station)
        if ids & used:
            raise ValueError(f"{gauge} has shared network IDs {sorted(ids & used)}")
        for key, other in footprints.items():
            if geom.intersects(other) and geom.intersection(other).area > AREA_TOL_M2:
                raise ValueError(f"{gauge} overlaps {key}")
        footprints[gauge] = geom
        used.update(ids)
        plan[station.role][gauge] = str(case)
        rows.append({"role": station.role, "regime": station.regime, **result})
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        pd.DataFrame(rows).to_csv(path / "inventory.csv", index=False)
        (path / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
        for name in ("inventory.csv", "manifest.json"):
            (path / name).replace(folder / name)
    print(
        f"Verified {len(rows)} watersheds and {sum(d['divides'] for d in rows)} divides."
    )


def fetch_cases(data, registry):
    pending = {}
    failed = []
    # USGS requests are independent. Process one spatial subset at a time to
    # bound raster memory and keep NetCDF operations on the main thread.
    with ThreadPoolExecutor(3) as pool:
        for gauge, station in registry.iterrows():
            root = data / "regional" / gauge
            if (root / "inputs/case.json").is_file():
                continue
            pending[pool.submit(observations, root, station, fetch=True)] = gauge
        for future in as_completed(pending):
            gauge = pending[future]
            try:
                result = collect(data, registry.loc[gauge], future.result())
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                print(f"{gauge} failed. {exc!r}", flush=True)
                failed.append(gauge)
            else:
                print(f"Verified {gauge} with {result['divides']} divides", flush=True)
    if failed:
        raise RuntimeError(f"Review incomplete stations {failed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", help="USGS gauge ID, weather, all, or verify")
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args()
    data = args.data.resolve()
    registry = stations()
    if args.task == "all":
        fetch_cases(data, registry)
        verify(data, registry)
    elif args.task == "weather":
        for gauge, station in registry.iterrows():
            if not (data / "regional" / gauge / "inputs").exists():
                validate_inputs(stage_weather(data, station), station)
                print(f"Staged weather for {gauge}", flush=True)
    elif args.task == "verify":
        verify(data, registry)
    else:
        if args.task not in registry.index:
            p.error("Gauge is absent from the regional registry")
        station = registry.loc[args.task]
        root = data / "regional" / station.name
        if (root / "inputs").exists():
            raise FileExistsError(root / "inputs")
        print(collect(data, station, observations(root, station, fetch=True)))


if __name__ == "__main__":
    main()
