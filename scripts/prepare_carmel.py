"""Prepare the two-gauge Carmel pilot from NGIAB's v2.2 fabric and NOAA AORC."""

import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr
import zarr
from data_processing import gpkg_utils, subset
from data_processing.forcings import get_cell_weights, weighted_sum_of_cells
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from neuralngen.distributed.attributes import NGIAB_V22
from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.forcings import align_aorc

START = pd.Timestamp("2018-09-01")
STOP = pd.Timestamp("2024-06-01")
FIELDS = ("APCP_surface", "TMP_2maboveground")
AORC = "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com"
_worker = local()


def fetch(root, year, key):
    """Cache just the necessary Zarr objects, never treating a missing chunk as zero."""
    name = f"{year}.zarr/{key}"
    path = root / name
    if path.is_file() and path.stat().st_size:
        return
    if not hasattr(_worker, "session"):
        retries = Retry(
            total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
        )
        _worker.session = requests.Session()
        _worker.session.mount("https://", HTTPAdapter(max_retries=retries))
    with _worker.session.get(f"{AORC}/{name}", timeout=(15, 60)) as response:
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not response.content:
            raise ValueError(f"Empty AORC object {name}")
        with TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / path.name
            tmp.write_bytes(response.content)
            tmp.replace(path)


def open_year(root, year, pool):
    fetch(root, year, ".zmetadata")
    path = root / f"{year}.zarr"
    group = zarr.open_consolidated(str(path), mode="r")
    keys = [
        f"{axis}/{i}"
        for axis in ("latitude", "longitude", "time")
        for i in range(ceil(group[axis].size / group[axis].chunks[0]))
    ]
    list(pool.map(lambda key: fetch(root, year, key), keys))
    return xr.open_zarr(path, consolidated=True, chunks=None)[list(FIELDS)]


def cutout(root, year, bounds, pool):
    west, south, east, north = bounds
    with open_year(root, year, pool) as ds:
        hours = pd.date_range(
            f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left"
        )
        if not ds.indexes["time"].equals(hours):
            raise ValueError(f"Unexpected AORC time axis for {year}")
        slices = {"time": hours.slice_indexer(START, STOP)}
        for axis, lo, hi in (("latitude", south, north), ("longitude", west, east)):
            coord = ds[axis].values
            if not np.allclose(np.diff(coord), 1 / 120, atol=1e-6):
                raise ValueError(f"Unexpected AORC {axis} grid")
            start, end = coord.searchsorted([lo, hi])
            if start < 1 or end >= len(coord):
                raise ValueError(f"Outside AORC {axis} extent")
            slices[axis] = slice(start - 1, end + 1)
        for field, unit in zip(FIELDS, ("kg/m^2", "K")):
            arr = ds[field]
            if arr.dims != tuple(slices) or arr.attrs["units"] != unit:
                raise ValueError(f"Unexpected AORC dimensions or units for {field}")
            ranges = [
                range(s.start // n, ceil(s.stop / n))
                for s, n in zip(slices.values(), arr.encoding["chunks"])
            ]
            keys = [
                f"{field}/{t}.{i}.{j}"
                for t in ranges[0]
                for i in ranges[1]
                for j in ranges[2]
            ]
            print(year, field, len(keys), "chunks", flush=True)
            list(pool.map(lambda key: fetch(root, year, key), keys))
        data = ds.isel(slices).load().rename({"latitude": "y", "longitude": "x"})
        return data.isel(y=slice(None, None, -1))


@dataclass(frozen=True)
class Basin:
    name: str
    outlet: str
    divides: int
    area_km2: float


CARMEL = Basin("carmel", "wb-3326500", 75, 640.226702)
# The Pasadena station is below two tributaries. The main reach alone omits
# their combined 7.4583 km². Compare discharge at all three incoming faces.
ARROYO_SECO = Basin("arroyo_seco", "nex-3333054", 6, 42.558300)


def build_subset(source, target, basin=CARMEL):
    """Check the upstream closure before subsetting the national v2.2 fabric."""
    network = load_network(source, outlet=basin.outlet)
    if len(network) != basin.divides or not np.isclose(
        sum(network.area_km2), basin.area_km2, atol=0.001, rtol=0
    ):
        raise ValueError(f"Expected the verified {basin.name} v2.2 network")
    if basin == CARMEL:
        upper_area = sum(
            area
            for area, nx in zip(network.upstream_area_km2, network.nexus_ids)
            if nx == "nex-3326496"
        )
        if not np.isclose(upper_area, 502.691852, atol=0.001, rtol=0):
            raise ValueError("Unexpected drainage area at Robles Del Rio")
    if target.exists():
        raise FileExistsError(target)
    ids = sorted(set(network.reach_ids + network.nexus_ids))
    gpkg_utils.create_empty_gpkg(target)
    with closing(sqlite3.connect(target, uri=True)) as db:
        db.execute(
            "ATTACH DATABASE ? AS src", (source.resolve().as_uri() + "?mode=ro",)
        )
        for table in subset.subset_tables:
            src = [row[1] for row in db.execute(f"PRAGMA src.table_info('{table}')")]
            dst = [row[1] for row in db.execute(f"PRAGMA main.table_info('{table}')")]
            if table == "hydrolocations" and dst == src + ["geom"]:
                # Legacy v2.2 stores hl_x/hl_y, without the template's optional Point.
                gpkg_utils.create_rTree_table(table, db)
                with db:
                    db.execute(
                        "INSERT INTO hydrolocations SELECT *, NULL FROM src.hydrolocations "
                        "WHERE id IN (SELECT id FROM main.flowpaths)"
                    )
                    db.execute(
                        "INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) "
                        "VALUES('hydrolocations','features','hydrolocations',5070)"
                    )
            elif src == dst:
                gpkg_utils.subset_table(table, ids, source, target)
            else:
                raise ValueError(f"Unexpected v2.2 column layout in {table}")
    gpkg_utils.add_triggers_to_gpkg(target)
    gpkg_utils.update_geopackage_metadata(target, hydrofabric=source)
    with closing(sqlite3.connect(target)) as db:
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Invalid NGIAB GeoPackage references")
    if load_network(target, outlet=basin.outlet) != network:
        raise ValueError("NGIAB subset differs from the national fabric")
    frame = gpd.read_file(target, layer="divides").to_crs(4326)
    if len(frame) != len(network) or not frame.geometry.is_valid.all():
        raise ValueError("Invalid divide geometry")
    return frame.set_index("divide_id").loc[list(network.divide_ids)].reset_index()


def zonal(data, frame):
    """NGIAB exact fractional-cell averaging in north-to-south raster order."""
    if not (np.all(np.diff(data.y) < 0) and np.all(np.diff(data.x) > 0)):
        raise ValueError(
            "Expected rows from north to south and columns from west to east"
        )
    weights = get_cell_weights(data.isel(time=0), frame, frame.crs.to_wkt()).loc[
        frame.divide_id
    ]
    # Check spatial coverage against the planar area of each polygon in grid units.
    pixel = abs(float(data.x[1] - data.x[0]) * float(data.y[1] - data.y[0]))
    area = np.array([poly.area for poly in frame.geometry])
    coverage = np.array([np.sum(c, dtype=np.float64) for c in weights.coverage])
    if not np.allclose(coverage * pixel, area, rtol=1e-4, atol=1e-12):
        raise ValueError("Incomplete AORC polygon coverage")
    output = xr.Dataset()
    output["ids"] = ("catchment-id", frame.divide_id.to_numpy(dtype=object))
    output["Time"] = ("time", data.time.values.astype("datetime64[s]").astype(np.int64))
    output["Time"].attrs["units"] = "seconds since 1970-01-01 00:00:00"
    for field in FIELDS:
        raster = (
            data[field].transpose("time", "y", "x").values.reshape(len(data.time), -1)
        )
        values = np.stack(
            [
                weighted_sum_of_cells(
                    raster, cells, np.asarray(fractions, dtype=np.float64)
                )
                for cells, fractions in zip(weights.cell_id, weights.coverage)
            ]
        )
        if not np.isfinite(values).all():
            raise ValueError(f"Missing AORC values in {field}")
        output[field] = (
            ("catchment-id", "time"),
            values,
            {"units": data[field].attrs["units"]},
        )
    return output


def prepare(source, root, *, basin=CARMEL, weather_cache=None):
    """Stage the fabric, hourly inputs and case together. Raw data stay in the cache."""
    root.mkdir(exist_ok=True, parents=True)
    destination = root / "inputs"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        fabric = stage / f"{basin.name}.gpkg"
        frame = build_subset(source, fabric, basin)
        with ThreadPoolExecutor(8) as pool:
            records = [
                zonal(
                    cutout(
                        weather_cache or root / "aorc", year, frame.total_bounds, pool
                    ),
                    frame,
                )
                for year in range(START.year, STOP.year + 1)
            ]
        raw = xr.concat(records, dim="time", data_vars="minimal", compat="equals")
        expected = (
            pd.date_range(START, STOP, freq="h")
            .to_numpy(dtype="datetime64[s]")
            .astype(np.int64)
        )
        if not np.array_equal(raw.Time, expected):
            raise ValueError("Unexpected AORC timestamps")
        path = stage / "aorc_hour_ending.nc"
        raw.to_netcdf(
            path, engine="netcdf4", encoding={k: {"zlib": True} for k in FIELDS}
        )
        align_aorc(path, frame.divide_id.tolist(), stage / "forcings.nc")
        config = {
            "fabric": fabric.name,
            "outlet": basin.outlet,
            "mapping": NGIAB_V22,
            "forcings": "forcings.nc",
            "observations": "../observations.csv",
            "train_start": "2018-10-01",
            "validation_start": "2022-10-01",
            "test_start": "2023-10-01",
        }
        (stage / "case.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return destination / "case.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path("/data/ngen")
    parser.add_argument(
        "fabric", type=Path, nargs="?", default=data / "hydrofabric/conus_nextgen.gpkg"
    )
    parser.add_argument("directory", type=Path, nargs="?", default=data / "carmel")
    args = parser.parse_args()
    print(prepare(args.fabric, args.directory))
