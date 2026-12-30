"""Emit a post hoc comparison of fitted terrain ranges and reserve outcomes.

Use only the standard library and read each prepared GeoPackage in read-only
mode. Return one row per reserved USGS outlet on standard output.
"""

import csv
import hashlib
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/ngiab_regional_v1"
DATA = Path("/data/ngen/regional")
REGISTRY = ROOT / "configs/ngiab_regional/stations.csv"
FIELDS = {"elev_mean": ("elevation", "m"), "slope_mean": ("slope", "m_per_km")}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Scoring archive mismatch at {path}")
    return path


def terrain(row, hashes):
    gauge = row["gauge"]
    folder = DATA / gauge / "inputs"
    case = folder / "case.json"
    cfg = json.loads(checked(case, hashes[str(case)]).read_text())
    if (
        cfg["outlet"] != row["outlet"]
        or cfg["fabric"] != f"{gauge}.gpkg"
        or cfg["mapping"]
        != {
            "elev_mean": {"column": "mean.elevation", "factor": 0.01},
            "slope_mean": {"column": "mean.slope", "degrees": True, "factor": 10.0},
        }
    ):
        raise ValueError(f"Unexpected terrain mapping at {gauge}")
    path = folder / cfg["fabric"]
    if row["role"] == "reserve":
        checked(path, hashes[str(path)])
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute(
            """
            SELECT d.divide_id, d.areasqkm, a."mean.elevation", a."mean.slope"
            FROM divides AS d JOIN "divide-attributes" AS a USING(divide_id)
            ORDER BY d.divide_id
            """
        ).fetchall()
    ids, area, elevation, slope = zip(*records)
    if (
        len(ids) != int(row["divides"])
        or len(set(ids)) != len(ids)
        or not all(math.isfinite(x) and x > 0 for x in area)
        or not all(math.isfinite(x) for x in elevation)
        or not all(0 <= x < 90 for x in slope)
        or not math.isclose(math.fsum(area), float(row["area_km2"]), abs_tol=0.0005)
    ):
        raise ValueError(f"Unexpected catchment geometry or attributes at {gauge}")
    return area, {
        "elev_mean": [x * 0.01 for x in elevation],
        "slope_mean": [10 * math.tan(math.radians(x)) for x in slope],
    }


def summarize(row, features, ranges, score):
    area, attrs = features
    total = math.fsum(area)
    result = {
        "gauge": row["gauge"],
        "name": row["name"],
        "regime": row["regime"],
        "divides": len(area),
        "area_km2": round(total, 9),
    }
    if score["location_id"] != row["outlet"] or not math.isclose(
        float(score["area_km2"]), total, rel_tol=1e-9
    ):
        raise ValueError(f"Scored outlet mismatch for {row['gauge']}")

    def record(label, indices):
        result[f"{label}_divides"] = len(indices)
        result[f"{label}_area_fraction"] = round(
            math.fsum(area[i] for i in indices) / total, 9
        )

    outside = set()
    for key, (field, unit) in FIELDS.items():
        low, high = ranges[key]
        result[f"train_{field}_min_{unit}"] = low
        result[f"train_{field}_max_{unit}"] = high
        x = attrs[key]
        result[f"{field}_min_{unit}"] = round(min(x), 9)
        result[f"{field}_max_{unit}"] = round(max(x), 9)
        below = {i for i, v in enumerate(x) if v < low}
        above = {i for i, v in enumerate(x) if v > high}
        record(f"{field}_below", below)
        record(f"{field}_above", above)
        outside.update(below | above)
    record("outside", outside)
    result["test_nse"] = score["nse"]
    result["test_volume_bias_pct"] = score["volume_bias_pct"]
    return result


def main():
    archive = RUN / "holdout"
    record = json.loads((archive / "provenance.json").read_text())
    hashes = record["input_sha256"]
    best = json.loads(
        checked(RUN / "best.json", hashes[str(RUN / "best.json")]).read_text()
    )
    path = (RUN / best["config"]).with_name("selection.json")
    selected = json.loads(checked(path, hashes[str(path)]).read_text())
    if (
        record["best"] != best
        or selected["fit_signature"] != record["fit_signature"]
        or selected["earliest_test_utc"] != "2023-10-01T00:00:00Z"
        or record["holdout_stop_exclusive"] != "2024-06-01T00:00:00Z"
    ):
        raise ValueError("Inconsistent export or test period")
    with checked(REGISTRY, hashes[str(REGISTRY)]).open() as stream:
        stations = list(csv.DictReader(stream))
    train = [r["gauge"] for r in stations if r["role"] == "train"]
    reserve = [r["gauge"] for r in stations if r["role"] == "reserve"]
    if (
        train != record["train"]
        or reserve != record["holdout"]
        or len(set(train + reserve)) != 80
    ):
        raise ValueError("Station order or assignment differs from the scored run")
    path = archive / "metrics.csv"
    with checked(path, record["output_sha256"][path.name]).open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["period"] == "test"]
    scores = {r["usgs_id"]: r for r in rows}
    if set(scores) != set(reserve) or len(rows) != len(reserve):
        raise ValueError("Expected one test score per reserved gauge")
    data = {r["gauge"]: terrain(r, hashes) for r in stations}
    ranges = selected["training_attribute_ranges"]
    for key in FIELDS:
        values = [x for g in train for x in data[g][1][key]]
        low, high = ranges[key]
        if len(values) != 2888 or not (
            math.isclose(min(values), low, rel_tol=1e-12)
            and math.isclose(max(values), high, rel_tol=1e-12)
        ):
            raise ValueError(f"Fitting range differs from selected export for {key}")
    results = [
        summarize(row, data[row["gauge"]], ranges, scores[row["gauge"]])
        for row in stations
        if row["role"] == "reserve"
    ]
    writer = csv.DictWriter(
        sys.stdout, fieldnames=results[0].keys(), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
