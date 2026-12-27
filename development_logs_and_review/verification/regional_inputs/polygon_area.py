"""Reconcile incremental basin areas with the original equal-area polygons.

Run at the repository root using /usr/bin/python3 and the installed GDAL.
Only networks in the checked source calendar are considered.
"""

import csv
import sqlite3
from contextlib import closing
from pathlib import Path

from osgeo import ogr

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/data/ngen/owp_snow")
FABRIC = Path("/data/ngen/hydrofabric/conus_nextgen.gpkg")


def polygons(ids):
    with closing(sqlite3.connect(FABRIC.as_uri() + "?mode=ro", uri=True)) as db:
        system = db.execute(
            """SELECT s.organization, s.organization_coordsys_id
            FROM gpkg_geometry_columns AS g
            JOIN gpkg_spatial_ref_sys AS s USING(srs_id)
            WHERE table_name = 'divides' AND column_name = 'geom'"""
        ).fetchall()
        assert system == [("EPSG", 5070)]
        db.execute("create temp table requested(id text primary key)")
        db.executemany("insert into requested values (?)", ((k,) for k in ids))
        rows = db.execute(
            """SELECT divide_id, areasqkm, geom FROM divides
               WHERE divide_id IN (SELECT id FROM requested)"""
        )
        for key, area, blob in rows:
            assert blob[:3] == b"GP\x00"
            flags = blob[3]
            assert not flags & 0b110000
            endian = "little" if flags & 1 else "big"
            assert int.from_bytes(blob[4:8], endian) == 5070
            envelope = (0, 32, 48, 48, 64)[(flags >> 1) & 7]
            geom = ogr.CreateGeometryFromWkb(blob[8 + envelope :])
            assert geom is not None and not geom.IsEmpty()
            yield key, area, geom.GetArea() / 1e6, bool(geom.IsValid())


def main():
    with (HERE.parent / "regional_trials/whole_divides.csv").open() as f:
        requested = list(csv.DictReader(f))
    roles = {row["divide_id"]: row["gauge_id"] for row in requested}
    assert len(roles) == len(requested) == 2348
    sites = {}
    for gauge in sorted(set(roles.values())):
        path = ARCHIVE / gauge / "network.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                """SELECT d.divide_id, f.id, d.areasqkm, f.areasqkm
                FROM divides d JOIN flowpaths f USING(divide_id)"""
            )
            for key, reach, local, reported in rows:
                if roles.get(key) == gauge:
                    assert key not in sites
                    sites[key] = (gauge, reach, local, reported)
    assert len(sites) == len(roles)
    result = []
    for key, source, geom, valid in polygons(roles):
        gauge, reach, local, reported = sites.pop(key)
        assert source == local and geom > 0
        result.append(
            {
                "gauge": gauge,
                "divide": key,
                "reach": reach,
                "polygon_valid": valid,
                "polygon_km2": geom,
                "divide_km2": local,
                "flowpath_km2": reported,
                "divide_error_pct": 100 * (local / geom - 1),
                "flowpath_error_pct": 100 * (reported / geom - 1),
                "area_warning": abs(local - reported) > local * 1e-6,
            }
        )
    assert not sites
    result.sort(key=lambda row: (row["gauge"], row["divide"]))
    with (HERE / "polygon_area.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    print(
        len(result), "polygons,", sum(row["polygon_valid"] for row in result), "valid"
    )
    for k in ("divide_error_pct", "flowpath_error_pct"):
        print(k, max(abs(row[k]) for row in result))
    for row in result:
        if row["area_warning"]:
            print(row)


if __name__ == "__main__":
    main()
