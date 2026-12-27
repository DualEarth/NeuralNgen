"""Compare the 77 NextGen footprints, HCDN polygons and CAMELS normalization areas."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely


def footprints(data, camels):
    root = data / "owp_snow"
    sites = pd.read_csv(root / "inventory.csv", dtype={"gauge": str}).set_index("gauge")
    ids = {}
    for gauge in sites.index:
        uri = (root / gauge / "network.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            ids[gauge] = [
                r[0]
                for r in db.execute("SELECT divide_id FROM divides ORDER BY divide_id")
            ]
    needed = sorted(set().union(*ids.values()))
    clause = ",".join("'" + d.replace("'", "''") + "'" for d in needed)
    divides = (
        gpd.read_file(
            data / "hydrofabric/conus_nextgen.gpkg",
            layer="divides",
            columns=["divide_id"],
            where=f"divide_id IN ({clause})",
        )
        .to_crs(5070)
        .set_index("divide_id", verify_integrity=True)
    )
    if set(divides.index) != set(needed) or not divides.is_valid.all():
        raise ValueError("Missing or invalid NextGen divide polygons")
    basins = gpd.read_file(camels / "HCDN_nhru_final_671.shp").to_crs(5070)
    basins.index = basins.hru_id.astype(int).astype(str).str.zfill(8)
    hcdn = basins.loc[sites.index].geometry.make_valid()
    ngen = gpd.GeoSeries(
        {g: shapely.union_all(divides.loc[div].geometry) for g, div in ids.items()},
        crs=5070,
    )
    for layer in (ngen, hcdn):
        train = layer.loc[sites.role == "train"].values
        holdout = layer.loc[sites.role == "holdout"].values
        for i, j in zip(*shapely.STRtree(holdout).query(train, predicate="intersects")):
            if train[i].intersection(holdout[j]).area > 0:
                raise ValueError("Training and holdout polygons overlap")
    rows = []
    for g, site in sites.iterrows():
        (header,) = (camels / "basin_mean_forcing/nldas").glob(
            f"**/{g}_*_forcing_leap.txt"
        )
        with header.open() as stream:
            next(stream)
            next(stream)
            normalization = int(next(stream)) / 1e6
        a, b = ngen[g], hcdn[g]
        area = a.intersection(b).area
        rows.append(
            {
                "gauge": g,
                "role": site.role,
                "ngen_km2": round(a.area / 1e6, 3),
                "camels_polygon_km2": round(b.area / 1e6, 3),
                "intersection_over_union": round(area / (a.area + b.area - area), 4),
                "nldas_km2": round(normalization, 3),
                "owp_vs_nldas_pct": round(100 * (site.area_km2 / normalization - 1), 2),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    footprints(Path("/data/ngen"), Path("/data/CAMELS_US")).to_csv(
        args.output, index=False
    )
