"""Synthetic raster checks. No HydroSHEDS downloads are required."""

import sqlite3
import struct
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from neuralngen.distributed.attributes import load_attributes
from neuralngen.distributed.fabric import write_example_gpkg

rasterio = pytest.importorskip("rasterio")
shapely = pytest.importorskip("shapely", minversion="2.0")
pyproj = pytest.importorskip("pyproj")
terrain_attributes = pytest.importorskip(
    "neuralngen.distributed.terrain"
).terrain_attributes


def _fabric(tmp_path, shapes, epsg=6933):
    path = write_example_gpkg(tmp_path / "polygons.gpkg")
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
        CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER);
        CREATE TABLE gpkg_spatial_ref_sys (srs_id INTEGER, definition TEXT);
        ALTER TABLE divides ADD COLUMN geom BLOB;
        """)
        db.execute(
            "INSERT INTO gpkg_geometry_columns VALUES ('divides','geom',?)", (epsg,)
        )
        db.execute(
            "INSERT INTO gpkg_spatial_ref_sys VALUES (?,?)",
            (epsg, pyproj.CRS.from_epsg(epsg).to_wkt()),
        )
        for i, shape in enumerate(shapes, 1):
            x0, y0, x1, y1 = shape.bounds
            header = b"GP\x00\x03" + struct.pack("<i4d", epsg, x0, x1, y0, y1)
            db.execute(
                "UPDATE divides SET geom=? WHERE divide_id=?",
                (header + shape.wkb, f"cat-{i}"),
            )
    return path


def _raster(path, grid, epsg=6933, *, bounds=None, scale=1.0, offset=0.0, unit=None):
    data = np.asarray(grid, dtype=float)
    h, w = data.shape
    transform = rasterio.transform.from_bounds(
        *(bounds or (0.0, 0.0, w, h)), width=w, height=h
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        crs=f"EPSG:{epsg}",
        width=w,
        height=h,
        count=1,
        dtype="float64",
        transform=transform,
        nodata=-9999.0,
    ) as ds:
        ds.write(data, 1)
        ds.scales = [scale]
        ds.offsets = [offset]
        if unit:
            ds.set_band_unit(1, unit)
    return path


def test_weighted_conversion_then_average_and_csv_roundtrip(tmp_path):
    fabric = _fabric(tmp_path, [shapely.box(0, 0, 1.25, 1), shapely.box(1.25, 0, 2, 1)])
    # Scaled pixels in cm are [200,700]. Only 25% of the second pixel
    # overlaps cat-1. Convert the angle to grade before averaging.
    dem = _raster(tmp_path / "dem.tif", [[20, 120]], scale=5, offset=100, unit="cm")
    slope = _raster(tmp_path / "slope.tif", [[0, 45]], unit="degrees")
    ids = ["cat-2", "cat-1"]
    data = terrain_attributes(
        fabric, ids, dem, slope, elevation_unit="cm", slope_unit="degrees"
    )
    np.testing.assert_allclose(data.values, [[7, 1000], [3, 200]], atol=1e-10)
    out = tmp_path / "attributes.csv"
    data.to_csv(out)
    pd.testing.assert_frame_equal(data, load_attributes(out, ids))


def test_holes_masked_background_and_subpixel_polygons(tmp_path):
    ring = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 2))
    fabric = _fabric(tmp_path, [ring, shapely.box(2.89, 0.05, 2.91, 0.1)])
    dem = _raster(tmp_path / "dem.tif", [[10, 10, 10], [10, -9999, 10], [10, 10, 18]])
    slope = _raster(tmp_path / "slope.tif", [[2]], bounds=(0, 0, 3, 3))
    data = terrain_attributes(
        fabric, ["cat-1", "cat-2"], dem, slope, elevation_unit="m", slope_unit="percent"
    )
    np.testing.assert_allclose(data.values, [[11, 20], [18, 20]])


def test_geographic_weights_and_independent_crs(tmp_path):
    # The upper cell has smaller area than the lower cell despite equal
    # width and height in degrees. A constant slope grid uses another CRS.
    bounds = (0.0, 40.0, 10.0, 60.0)
    fabric = _fabric(tmp_path, [shapely.box(*bounds)], 4326)
    dem = _raster(tmp_path / "dem.tif", [[10], [20]], 4326, bounds=bounds)
    slope = _raster(
        tmp_path / "slope.tif", [[0.015]], 3857, bounds=(-1e5, 1e6, 4e6, 9e6)
    )
    data = terrain_attributes(
        fabric, ["cat-1"], dem, slope, elevation_unit="m", slope_unit="m/m"
    )
    assert 15.4 < data.elev_mean.iloc[0] < 15.6
    assert data.slope_mean.iloc[0] == pytest.approx(15.0)


def test_missing_data_and_wrong_inputs(tmp_path):
    fabric = _fabric(tmp_path, [shapely.box(0, 0, 2, 1)])
    dem = _raster(tmp_path / "dem.tif", [[200, -9999]])
    grade = _raster(tmp_path / "grade.tif", [[0, 5]], unit="percent")
    aca = _raster(tmp_path / "north-america_ACA_1s_v2r0.tif", [[7, 11]])
    small = _raster(tmp_path / "small.tif", [[123]])
    with pytest.raises(ValueError, match="coverage 50"):
        terrain_attributes(
            fabric, ["cat-1"], dem, grade, elevation_unit="m", slope_unit="percent"
        )
    with pytest.raises(ValueError, match="extent"):
        terrain_attributes(
            fabric, ["cat-1"], small, grade, elevation_unit="m", slope_unit="percent"
        )
    with pytest.raises(ValueError, match="conflicts"):
        terrain_attributes(
            fabric, ["cat-1"], dem, grade, elevation_unit="m", slope_unit="degrees"
        )
    with pytest.raises(ValueError, match="accumulation"):
        terrain_attributes(
            fabric, ["cat-1"], aca, grade, elevation_unit="m", slope_unit="percent"
        )


def test_large_window_is_tiled(tmp_path):
    fabric = _fabric(tmp_path, [shapely.box(0, 0, 260, 131)])
    data = np.arange(260 * 131).reshape(131, 260)
    dem = _raster(tmp_path / "dem.tif", data)
    slope = _raster(tmp_path / "slope.tif", np.full((131, 260), 12.0))
    result = terrain_attributes(
        fabric, ["cat-1"], dem, slope, elevation_unit="m", slope_unit="m/km"
    )
    np.testing.assert_allclose(result.values, [[data.mean(), 12.0]])


def test_divide_crs_and_geometry_are_required(tmp_path):
    dem = _raster(tmp_path / "dem.tif", [[10]])
    slope = _raster(tmp_path / "slope.tif", [[1]])
    empty = write_example_gpkg(tmp_path / "no_geometry.gpkg")
    with pytest.raises(ValueError, match="gpkg_geometry"):
        terrain_attributes(
            empty, ["cat-1"], dem, slope, elevation_unit="m", slope_unit="m/m"
        )
    fabric = _fabric(tmp_path, [shapely.box(0, 0, 1, 1)])
    with closing(sqlite3.connect(fabric)) as db, db:
        db.execute("UPDATE gpkg_geometry_columns SET srs_id=4326")
        db.execute("UPDATE gpkg_spatial_ref_sys SET srs_id=4326")
    with pytest.raises(ValueError, match="inconsistent CRS"):
        terrain_attributes(
            fabric, ["cat-1"], dem, slope, elevation_unit="m", slope_unit="m/m"
        )


@pytest.mark.parametrize("band", [0, 1])
def test_raster_unit_tags_must_agree(tmp_path, band):
    fabric = _fabric(tmp_path, [shapely.box(0, 0, 1, 1)])
    dem = _raster(tmp_path / "dem.tif", [[10000]])
    slope = _raster(tmp_path / "slope.tif", [[3]], unit="%")
    # Many GeoTIFF writers set metadata tags but omit the GDAL band unit.
    with rasterio.open(dem, "r+") as ds:
        ds.update_tags(band, units="centimetres")
    with pytest.raises(ValueError, match="conflicts"):
        terrain_attributes(
            fabric, ["cat-1"], dem, slope, elevation_unit="m", slope_unit="percent"
        )
    result = terrain_attributes(
        fabric, ["cat-1"], dem, slope, elevation_unit="cm", slope_unit="percent"
    )
    np.testing.assert_allclose(result.values, [[100, 30]])
    with rasterio.open(slope, "r+") as ds:
        ds.update_tags(band, UNITTYPE="degrees")
    with pytest.raises(ValueError, match="conflicts"):
        terrain_attributes(
            fabric, ["cat-1"], dem, slope, elevation_unit="cm", slope_unit="percent"
        )
