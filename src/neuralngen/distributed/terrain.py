"""Compute canonical OWP static inputs from two documented terrain rasters.

This optional preprocessing step needs rasterio, pyproj and shapely. Both
inputs represent local terrain. HydroSHEDS ACA is accumulated drainage area
and cannot substitute for either of these rasters.
"""

from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio.features import geometry_window
from rasterio.windows import Window

from .fabric import _columns, _reader, _request, _validated_ids


def _polygons(path, ids):
    """Stream selected divides. GeoPackageBinary may include an optional envelope."""
    with _reader(path) as db:
        _columns(db, "gpkg_geometry_columns")
        _columns(db, "gpkg_spatial_ref_sys")
        meta = db.execute("""SELECT g.column_name, g.srs_id, s.definition
            FROM gpkg_geometry_columns g JOIN gpkg_spatial_ref_sys s USING(srs_id)
            WHERE g.table_name='divides'""").fetchall()
        if len(meta) != 1:
            raise ValueError("Expected one divides geometry column and a defined CRS")
        column, srs_id, wkt = meta[0]
        source = CRS.from_wkt(wkt)
        quoted = '"' + column.replace('"', '""') + '"'
        _request(db, ids)
        remaining = set(ids)
        for key, blob in db.execute(
            f"SELECT divide_id,{quoted} FROM divides WHERE divide_id IN (SELECT id FROM temp.requested)"
        ):
            if key not in remaining:
                raise ValueError(f"Duplicate geometry for {key}")
            remaining.remove(key)
            if not isinstance(blob, bytes) or len(blob) < 9 or blob[:3] != b"GP\x00":
                raise ValueError(f"Invalid GeoPackage geometry header for {key}")
            flags = blob[3]
            envelope = (flags >> 1) & 7
            code = int.from_bytes(
                blob[4:8], "little" if flags & 1 else "big", signed=True
            )
            if flags & 0xF0 or envelope > 4 or code != srs_id:
                raise ValueError(
                    f"Empty or unsupported geometry or inconsistent CRS for {key}"
                )
            start = 8 + (0, 32, 48, 48, 64)[envelope]
            polygon = shapely.from_wkb(blob[start:], on_invalid="ignore")
            if (
                polygon is None
                or polygon.geom_type not in ("Polygon", "MultiPolygon")
                or polygon.is_empty
                or not polygon.is_valid
            ):
                raise ValueError(f"Expected valid divide polygon for {key}")
            yield key, source, polygon
        if remaining:
            raise ValueError(f"Missing geometry for {min(remaining)}")


def _project(geometry, transformer):
    def xy(points):
        return np.column_stack(
            transformer.transform(points[:, 0], points[:, 1], errcheck=True)
        )

    return shapely.transform(geometry, xy)


def _windows(src, polygon):
    """Limit each intersection and read to at most 128 by 128 source pixels."""
    region = geometry_window(src, [polygon])
    for row in range(int(region.row_off), int(region.row_off + region.height), 128):
        for col in range(int(region.col_off), int(region.col_off + region.width), 128):
            yield Window(
                col,
                row,
                min(128, region.col_off + region.width - col),
                min(128, region.row_off + region.height - row),
            )


def _convert(values, unit):
    if unit in {"m/km", "m/m", "degrees", "percent"} and (values < 0).any():
        raise ValueError("Negative terrain slope")
    if unit == "degrees":
        if (values >= 90).any():
            raise ValueError("Slope angles must be below 90 degrees")
        return 1000 * np.tan(np.deg2rad(values))
    return values * {"m": 1, "cm": 0.01, "m/km": 1, "m/m": 1000, "percent": 10}[unit]


class _Layer:
    def __init__(self, src, unit):
        self.src = src
        self.unit = unit
        t = src.transform
        if not src.crs or src.count != 1 or t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError("Expected a single-band north-up terrain raster with CRS")
        if any(
            s in Path(src.name).stem.upper().split("_") for s in ("ACA", "ACC", "DIR")
        ):
            raise ValueError(
                "HydroSHEDS flow accumulation and direction are not terrain inputs"
            )
        # A GeoTIFF can declare units through GDAL or ordinary metadata.
        # Check every declaration, including contradictory declarations.
        labels = [src.units[0]]
        labels.extend(
            value
            for band in (0, 1)
            for name, value in src.tags(band).items()
            if name.lower() in {"units", "unit", "unittype"}
        )
        alias = {
            "meter": "m",
            "meters": "m",
            "metre": "m",
            "metres": "m",
            "centimeter": "cm",
            "centimeters": "cm",
            "centimetre": "cm",
            "centimetres": "cm",
            "%": "percent",
            "degree": "degrees",
        }
        for value in labels:
            label = (value or "").strip().lower()
            if label and alias.get(label, label) != unit:
                raise ValueError(
                    f"Requested {unit} conflicts with raster units {label} in {src.name}"
                )
        # Equal-area projection weights geographic grids by physical area.
        self.equal_area = Transformer.from_crs(src.crs, "EPSG:6933", always_xy=True)
        self.to_grid = None

    def mean(self, key, source, geometry):
        src = self.src
        if self.to_grid is None:
            self.to_grid = Transformer.from_crs(source, src.crs, always_xy=True)
        polygon = _project(geometry, self.to_grid)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"Invalid polygon after CRS transform for {key}")
        uncovered = polygon.difference(shapely.box(*src.bounds)).area
        if uncovered > polygon.area * 1e-10:
            raise ValueError(f"Raster extent misses part of {key} in {src.name}")
        shapely.prepare(polygon)
        area = integral = missing = 0.0
        for tile in _windows(src, polygon):
            t = src.window_transform(tile)
            left = t.c + t.a * np.arange(tile.width)[None, :]
            top = t.f + t.e * np.arange(tile.height)[:, None]
            cells = shapely.box(left, top + t.e, left + t.a, top)
            inside = shapely.intersects(polygon, cells)
            if not inside.any():
                continue
            clipped = cells[inside]
            boundary = ~shapely.contains(polygon, clipped)
            clipped[boundary] = shapely.intersection(clipped[boundary], polygon)
            weights = shapely.area(_project(clipped, self.equal_area))
            pixels = src.read(1, window=tile, masked=True, out_dtype="float64")[inside]
            x = pixels.data * src.scales[0] + src.offsets[0]
            valid = (weights > 0) & ~np.ma.getmaskarray(pixels) & np.isfinite(x)
            missing += weights[~valid].sum()
            area += weights[valid].sum()
            integral += np.sum(weights[valid] * _convert(x[valid], self.unit))
        if not math.isfinite(integral) or not math.isfinite(area) or area <= 0:
            raise ValueError(f"No usable terrain support for {key} in {src.name}")
        if missing > area * 1e-10:
            raise ValueError(
                f"Masked terrain for {key} in {src.name}, coverage {area / (area + missing):.4%}"
            )
        return integral / area


def terrain_attributes(
    fabric: str | Path,
    divide_ids: Sequence[str],
    elevation_raster: str | Path,
    slope_raster: str | Path,
    *,
    elevation_unit: str,
    slope_unit: str,
) -> pd.DataFrame:
    """Average local pixel values over NextGen divide footprints.

    Supply elevation units m or cm, and slope units m/km, m/m, percent
    or degrees. Metadata scale and offset apply before unit conversions.
    Both layers must fully cover each divide. The grids may differ.
    The result can be written with to_csv(path) for load_attributes().
    """
    if elevation_unit not in ("m", "cm") or slope_unit not in (
        "m/km",
        "m/m",
        "percent",
        "degrees",
    ):
        raise ValueError(
            "Expected elevation in m or cm and slope in m/km, m/m, percent or degrees"
        )
    ids = _validated_ids(divide_ids)
    rows = {}
    with rasterio.open(elevation_raster) as dem, rasterio.open(
        slope_raster
    ) as grade, closing(_polygons(fabric, ids)) as polygons:
        elevation = _Layer(dem, elevation_unit)
        slope = _Layer(grade, slope_unit)
        for key, source, polygon in polygons:
            rows[key] = (
                elevation.mean(key, source, polygon),
                slope.mean(key, source, polygon),
            )
    return pd.DataFrame(
        [rows[k] for k in ids],
        index=pd.Index(ids, name="divide_id"),
        columns=["elev_mean", "slope_mean"],
    )
