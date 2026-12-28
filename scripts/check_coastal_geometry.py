"""Check prepared coastal basins with the same Python environment as prepare_coastal.

Read only completed inputs/case.json cases under the supplied data root. The
station inventory also includes sites rejected during observation screening.
coordinates.csv caches WGS84 points and drainage areas from the USGS monitoring
locations API. All distances use straight lines in CONUS Albers (EPSG 5070).
A nexus gauge sums all incoming faces. Its nearest channel distance and its
distance to the modeled outlet point measure different offsets.

The default report includes only gauges with a direct fabric crosswalk.
Use --supplemental for the separate spatial matches in supplemental.csv.
This report also checks disjointness with the original regional cases.
"""

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from neuralngen.distributed.data import load_study
from neuralngen.distributed.fabric import load_network

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/coastal"
OUTPUT = ROOT / "development_logs_and_review/verification/coastal/geometry.csv"
# Roundoff in double-precision projected polygon sums, in square metres.
AREA_TOL_M2 = 0.001
MAX_DISTANCE_M = 110.0
SUPPLEMENTAL_OUTPUT = OUTPUT.with_name("geometry_supplemental.csv")


def inventory():
    def table(name):
        frame = pd.read_csv(CONFIG / name, dtype={"gauge": str})
        return frame.set_index("gauge", verify_integrity=True)

    direct = table("stations.csv")
    supplemental = table("supplemental.csv")
    if supplemental[["terminal", "reason"]].isna().any().any():
        raise ValueError("Incomplete supplemental station mapping")
    # A station cannot belong to both sets. Only the separate registry can
    # authorize a spatial match, irrespective of missing crosswalk records.
    sites = pd.concat(
        [direct.assign(supplemental=False), supplemental.assign(supplemental=True)],
        verify_integrity=True,
    )
    sites = sites.join(table("coordinates.csv"), how="left", validate="one_to_one")
    if (
        sites.drop(columns=["terminal", "reason"]).isna().any().any()
        or not sites.reported_mi2.eq(sites.usgs_mi2).all()
    ):
        raise ValueError("Incomplete station metadata or conflicting USGS areas")
    points = gpd.points_from_xy(sites.longitude, sites.latitude, crs=4326)
    return gpd.GeoDataFrame(sites, geometry=points).to_crs(5070)


def spatial_match(station, terminals, divides):
    """Require a unique nearest incoming reach and its own contributing polygon."""
    distances = terminals.distance(station.geometry)
    nearest = distances[distances == distances.min()]
    if (
        len(nearest) != 1
        or nearest.index[0] != station.terminal
        or nearest.iloc[0] > MAX_DISTANCE_M
    ):
        raise ValueError(
            f"{station.name} expected the registered terminal within 110 m"
        )
    divide = terminals.at[station.terminal, "divide_id"]
    if divide not in divides.index or not divides.at[divide, "geometry"].contains(
        station.geometry
    ):
        raise ValueError(f"{station.name} outside the matching terminal divide")
    return divide


def network_ids(net):
    return set(net.divide_ids) | set(net.reach_ids) | set(net.nexus_ids)


def references(data, fallback):
    """Read the direct coastal sites and both initial training networks."""
    plan = json.loads((CONFIG / "plan.json").read_text())
    initial = [data / site for site in plan["initial"]]
    direct = set(plan["additional"] + plan["holdouts"]) - set(fallback)
    for folder in initial + [data / "coastal" / key for key in sorted(direct)]:
        case = folder / "inputs/case.json"
        cfg = json.loads(case.read_text())
        path = case.parent / cfg["fabric"]
        net = load_network(path, outlet=cfg["outlet"])
        divides = layer(path, "divides", "divide_id", net.divide_ids)
        yield folder.name, network_ids(net), divides.geometry.union_all()


def preflight(source, station):
    """Check spatial matches on the national fabric before fetching weather."""
    net = load_network(source, outlet=station.outlet)
    terminals = {r for r, j in zip(net.reach_ids, net.downstream) if j < 0}
    bounds = station.geometry.buffer(MAX_DISTANCE_M).bounds

    def nearby(name, key):
        data = gpd.read_file(source, layer=name, bbox=bounds)
        if data.crs is None or data.crs.to_epsg() != 5070:
            raise ValueError(f"Expected EPSG 5070 in {name}")
        return data.set_index(key, verify_integrity=True)

    paths = nearby("flowpaths", "id")
    spatial_match(
        station, paths[paths.index.isin(terminals)], nearby("divides", "divide_id")
    )


def layer(path, name, key, expected):
    data = gpd.read_file(path, layer=name)
    if name == "nexus" and "poi_id" in data:
        # A v2.2 junction can carry several points of interest (Redwood Creek).
        # Compare every other field, including geometry and the receiving reach.
        # The source rows stay intact. Conflicting junctions fail the unique
        # index check below just as they do for the other layers.
        repeated = data.loc[data.duplicated(key, keep=False)]
        if repeated.poi_id.isna().any() or repeated.duplicated([key, "poi_id"]).any():
            raise ValueError(f"{path.stem} ambiguous points of interest in nexus")
        data = data.drop(columns="poi_id").drop_duplicates()
    data = data.set_index(key, verify_integrity=True)
    if set(data.index) != set(expected):
        raise ValueError(f"{path.stem} {name} IDs differ from the active model")
    if data.crs is None or data.crs.to_epsg() != 5070:
        raise ValueError(f"{path.stem} {name} requires EPSG 5070")
    if not data.is_valid.all() or data.is_empty.any():
        raise ValueError(f"{path.stem} invalid, missing or empty geometry in {name}")
    return data


def check_case(case, station):
    site = station.name
    cfg = json.loads(case.read_text())
    path = case.parent / cfg["fabric"]
    source = (case.parent / cfg["observations"]).with_suffix(".json")
    obs = json.loads(source.read_text())["gauges"]
    study = load_study(case)
    net = study.domain.network
    (gauge,) = study.gauges
    if (
        set(obs) != {site}
        or obs[site]["location_id"] != station.outlet
        or cfg["outlet"] != station.outlet
        or gauge.location_id != station.outlet
    ):
        raise ValueError(f"{site} inconsistent observation and outlet mapping")

    divides = layer(path, "divides", "divide_id", net.divide_ids)
    paths = layer(path, "flowpaths", "id", net.reach_ids)
    nodes = layer(path, "nexus", "id", net.nexus_ids)
    if len(divides) != station.divides or not divides.area.gt(0).all():
        raise ValueError(f"{site} unexpected divide count or zero area")
    terminals = [net.reach_ids[i] for i in gauge.faces]
    if set(terminals) != {r for r, j in zip(net.reach_ids, net.downstream) if j < 0}:
        raise ValueError(f"{site} gauge misses an active terminal reach")
    (nexus,) = paths.loc[terminals, "toid"].unique()
    terminal_paths = paths.loc[terminals]
    crosswalk_reach = None
    if station.supplemental:
        matched_divide = spatial_match(station, terminal_paths, divides)
    else:
        locations = gpd.read_file(path, layer="hydrolocations", ignore_geometry=True)
        match = locations[
            (locations.hl_reference == "gages") & (locations.hl_link == site)
        ]
        if len(match) != 1:
            raise ValueError(f"{site} expected a single hydrofabric gauge crosswalk")
        crosswalk_reach = match.iloc[0].id
        if crosswalk_reach not in terminals or match.iloc[0].nex_id != nexus:
            raise ValueError(f"{site} inconsistent hydrofabric gauge crosswalk")

    # Derive runoff area independently from the individual projected polygons.
    footprint = divides.geometry.union_all()
    polygon_m2 = math.fsum(divides.area)
    overlap_m2 = polygon_m2 - footprint.area
    delta_m2 = divides.area - divides.areasqkm * 1e6
    if (
        not delta_m2.abs().le(AREA_TOL_M2).all()
        or abs(overlap_m2) > AREA_TOL_M2
        or abs(polygon_m2 - gauge.area_km2 * 1e6) > AREA_TOL_M2
        or not math.isclose(gauge.area_km2, station.area_km2, abs_tol=0.0005)
    ):
        raise ValueError(f"{site} polygon, divide, gauge or configured area mismatch")

    reported = station.usgs_mi2 * 1.609344**2
    error_pct = 100 * (gauge.area_km2 / reported - 1)
    inside = footprint.covers(station.geometry)
    if not abs(error_pct) <= 5 or not inside:
        raise ValueError(f"{site} gauge outside watershed or area error above 5%")
    # Compare by divide ID. Equal and opposite discrepancies cancel in the total.
    by_reach = paths.reset_index().set_index("divide_id", verify_integrity=True)
    if not divides.id.equals(by_reach.id.reindex(divides.index)):
        raise ValueError(f"{site} inconsistent flowpath mapping")
    local = divides.areasqkm - by_reach.areasqkm
    if not np.isfinite(local).all():
        raise ValueError(f"{site} missing area or inconsistent reach-to-divide IDs")
    changed = local[local.abs().gt(divides.areasqkm * 1e-6)].sort_index()
    differences = "|".join(
        f"{divides.at[key, 'id']}={delta:+.6f}" for key, delta in changed.items()
    )
    distances = terminal_paths.distance(station.geometry)
    covered = {}
    for phase in ("train", "validation", "test"):
        values = study.observed[0, getattr(study, phase)].numpy()
        valid = values[np.isfinite(values)]
        coverage = len(valid) / len(values)
        if coverage < 0.8 or np.unique(valid).size < 2:
            raise ValueError(f"{site} insufficient discharge record in {phase}")
        covered[phase + "_coverage_pct"] = round(100 * coverage, 3)
    result = {
        "gauge": site,
        "outlet": gauge.location_id,
        "divides": len(divides),
        "terminal_faces": len(terminals),
        "polygon_km2": round(polygon_m2 / 1e6, 6),
        "divide_km2": round(math.fsum(divides.areasqkm), 6),
        "gauge_km2": round(gauge.area_km2, 6),
        "usgs_km2": round(reported, 6),
        "area_error_pct": round(error_pct, 4),
        "max_polygon_error_m2": round(delta_m2.abs().max(), 7),
        "internal_overlap_m2": round(max(0, overlap_m2), 3),
        "gauge_in_basin": inside,
        "nearest_terminal": distances.idxmin(),
        "terminal_line_distance_m": round(distances.min(), 2),
        "crosswalk_reach": crosswalk_reach,
        "crosswalk_line_distance_m": round(distances[crosswalk_reach], 2)
        if crosswalk_reach
        else None,
        "outlet_nexus": nexus,
        "outlet_point_distance_m": round(
            nodes.at[nexus, "geometry"].distance(station.geometry), 2
        ),
        "local_area_disagreements": len(changed),
        "divide_minus_flowpath_km2": differences,
        **covered,
    }
    if station.supplemental:
        result.update(
            matched_divide=matched_divide, spatial_mapping_reason=station.reason
        )
    return result, network_ids(net), footprint


def check_all(data, *, supplemental=False):
    stations = inventory()
    reserves = stations.index[stations.supplemental]
    cases = {
        p.parents[1].name: p for p in (data / "coastal").glob("*/inputs/case.json")
    }
    if supplemental:
        if set(reserves) - cases.keys():
            raise FileNotFoundError(
                "Prepare both supplemental reserves before checking"
            )
        targets = list(reserves)
        basins = {key: (ids, geom) for key, ids, geom in references(data, reserves)}
    else:
        targets = sorted(cases.keys() - set(reserves))
        basins = {}
    if not targets:
        raise FileNotFoundError(f"No coastal cases under {data}")
    rows = []
    for site in targets:
        row, ids, footprint = check_case(cases[site], stations.loc[site])
        basins[site] = ids, footprint
        rows.append(row)
    for row in rows:
        site = row["gauge"]
        ids, footprint = basins[site]
        shared, overlaps = set(), []
        for other, (keys, geometry) in basins.items():
            if other == site:
                continue
            shared.update(ids & keys)
            if footprint.intersection(geometry).area > AREA_TOL_M2:
                overlaps.append(other)
        if shared or overlaps:
            raise ValueError(f"{site} shared IDs {sorted(shared)}, overlaps {overlaps}")
        row["other_basins_checked"] = len(basins) - 1
        row["shared_ids"] = len(shared)
        row["overlapping_basins"] = len(overlaps)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument(
        "--supplemental", action="store_true", help="Verify only the spatial reserves"
    )
    args = parser.parse_args()
    report = check_all(args.data, supplemental=args.supplemental)
    output = SUPPLEMENTAL_OUTPUT if args.supplemental else OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)
    print(
        f"Verified {len(report)} independent cases and {report.divides.sum()} divides"
    )
