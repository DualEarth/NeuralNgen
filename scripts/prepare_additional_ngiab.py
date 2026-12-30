"""Prepare or recheck the separate, unassigned CAMELS collection on the GB10."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import prepare_regional_ngiab as regional
from check_coastal_geometry import AREA_TOL_M2, check_case, preflight
from ngiab_cases import load_case
from prepare_carmel import Basin, prepare
from prepare_owp_snow import index_source, upstream

from neuralngen.distributed.camels import match_branches

CONFIG = regional.ROOT / "configs/ngiab_additional"
AREAS = Path("/data/CAMELS_US/camels_attributes_v2.0/camels_owp.txt")


def stations(config=CONFIG, areas=AREAS):
    def read(name):
        return pd.read_csv(
            config / name, dtype={"gauge": str, "huc_02": str}
        ).set_index("gauge", verify_integrity=True)

    rows = read("stations.csv")
    spatial = read("spatial.csv")
    if (
        len(rows) != 30
        or not rows.index.str.fullmatch("[0-9]{8}").all()
        or not rows.role.eq("unassigned").all()
        or rows.index.intersection(regional.stations().index).size
        or rows.isna().any().any()
    ):
        raise ValueError("Expected 30 distinct, unassigned, additional USGS gauges")
    if (
        spatial.isna().any().any()
        or not spatial.index.isin(rows.index).all()
        or not spatial.terminal.eq(rows.outlet.loc[spatial.index]).all()
        or spatial.tag.eq(spatial.terminal).any()
    ):
        raise ValueError("Invalid spatial outlet registry")

    owp = pd.read_csv(areas, sep=";", dtype={"gauge_id": str}).set_index(
        "gauge_id", verify_integrity=True
    )
    rows["owp_km2"] = owp.area_sqkm
    error = rows.area_km2 / (rows.usgs_mi2 * 1.609344**2) - 1
    if not (
        rows.usgs_mi2.gt(0)
        & error.abs().le(0.05)
        & np.isclose(rows.area_km2, rows.owp_km2, rtol=1e-6, atol=1e-6)
    ).all():
        raise ValueError("Check USGS and CAMELS OWP drainage areas")
    points = gpd.points_from_xy(rows.longitude, rows.latitude, crs=4326)
    rows["supplemental"] = rows.index.isin(spatial.index)
    return gpd.GeoDataFrame(rows.join(spatial), geometry=points).to_crs(5070)


def check_outlets(source, registry):
    """Resolve the unique OWP catchment at each tagged junction on the national fabric."""
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        index_source(db, source)
        db.execute("CREATE INDEX station_links ON gauges(hl_link)")
        for gauge, site in registry.iterrows():
            links = db.execute(
                "SELECT DISTINCT id, nex_id FROM gauges WHERE hl_link=?", (gauge,)
            ).fetchall()
            if len(links) != 1:
                raise ValueError(f"Expected one national gauge link for {gauge}")
            tag, nexus = links[0]
            branches = upstream(db, nexus)
            areas = {f: math.fsum(t[2] for t in b) for f, b in branches.items()}
            faces = set(match_branches(areas, site.owp_km2))
            selected = set(branches) if site.outlet == nexus else {site.outlet}
            if faces != selected or tag not in branches:
                raise ValueError(f"Wrong tributaries at {gauge}")
            if any(t[3] is not None for f in faces for t in branches[f]):
                raise ValueError(f"Upstream waterbody at {gauge}")
            if site.supplemental:
                if tag != site.tag or tag in faces:
                    raise ValueError(f"Changed spatial mapping at {gauge}")
                preflight(source, site)
            elif tag not in faces:
                raise ValueError(f"Missing registered spatial mapping for {gauge}")


def previous(data):
    used = regional.existing_ids(data)
    footprints = {}
    for gauge in regional.stations().index:
        path = data / "regional" / gauge / "inputs" / f"{gauge}.gpkg"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for row in db.execute("SELECT divide_id, id, toid FROM flowpaths"):
                used.update(row)
        polygons = gpd.read_file(path, layer="divides").to_crs(5070)
        footprints[gauge] = polygons.geometry.union_all()
    return used, footprints


def verify_one(case, site, used, footprints):
    regional.observations(case.parents[1], site)
    regional.validate_inputs(case, site)
    result, ids, geom = check_case(case, site)
    net = load_case(case).domain.network
    if result["local_area_disagreements"] or any(
        slope <= 0 for slope, down in zip(net.slope, net.downstream) if down < 0
    ):
        raise ValueError(f"Review local areas or terminal slopes at {site.name}")
    if ids & used:
        raise ValueError(f"Shared network IDs at {site.name}")
    for gauge, other in footprints.items():
        if geom.intersects(other) and geom.intersection(other).area > AREA_TOL_M2:
            raise ValueError(f"{site.name} overlaps {gauge}")
    used.update(ids)
    footprints[site.name] = geom
    return {"role": site.role, "regime": site.regime, **result}


def collect(data, registry, *, fetch):
    base = data / "regional_additional"
    source = data / "hydrofabric/conus_nextgen.gpkg"
    check_outlets(source, registry)
    used, footprints = previous(data)
    rows, cases = [], {}
    for gauge, site in registry.iterrows():
        root = base / gauge
        pending = base / ".pending" / gauge
        if fetch and not root.exists():
            regional.observations(pending, site, fetch=True)
            if not (pending / "inputs/case.json").exists():
                prepare(
                    source,
                    pending,
                    basin=Basin(
                        gauge, site.outlet, int(site.divides), float(site.area_km2)
                    ),
                    weather_cache=base / "aorc",
                )
            case = pending / "inputs/case.json"
            rows.append(verify_one(case, site, used, footprints))
            pending.rename(root)
        else:
            rows.append(verify_one(root / "inputs/case.json", site, used, footprints))
        cases[gauge] = str(root / "inputs/case.json")
        print(f"Verified {gauge} with {site.divides} divides", flush=True)

    outputs = {
        "inventory.csv": pd.DataFrame(rows).to_csv(index=False),
        "manifest.json": json.dumps({"unassigned": cases}, indent=2) + "\n",
    }
    if fetch:
        with TemporaryDirectory(dir=base) as tmp:
            for name, text in outputs.items():
                path = Path(tmp) / name
                path.write_text(text)
                path.replace(base / name)
    else:
        for name, text in outputs.items():
            if (base / name).read_text() != text:
                raise ValueError(f"Recomputed {name} differs from the published file")
    print(
        f"Verified {len(rows)} watersheds and {sum(r['divides'] for r in rows)} divides."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("all", "verify"))
    parser.add_argument("--data", type=Path, default=regional.DATA)
    args = parser.parse_args()
    collect(args.data.resolve(), stations(), fetch=args.task == "all")
