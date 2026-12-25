"""Build disjoint OWP snow cases from CAMELS and the national v2.2 fabric.

Only the geometry-free channel tables and mapped terrain are copied. The
shared CAMELS archive and the original national GeoPackage remain read-only.
"""

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import torch

from neuralngen.distributed.__main__ import _publish
from neuralngen.distributed.attributes import NGIAB_V22
from neuralngen.distributed.camels import match_branches
from neuralngen.distributed.data import load_study
from neuralngen.utils import Config

CONFIG = Path(__file__).resolve().parents[1] / "configs/owp_snow/lumped.yml"
# Index only the columns needed for routing in this version of the hydrofabric.
TABLES = {
    "flowpaths": ("id,toid,divide_id,areasqkm,tot_drainage_areasqkm", ["id", "toid"]),
    "nexus": ("id,toid", ["id", "toid"]),
    "divides": ("id,areasqkm,divide_id,toid", ["divide_id", "toid"]),
    "flowpath-attributes": (
        (
            "id,toid,gage,gage_nex_id,WaterbodyID,waterbody_nex_id,"
            "Length_m,BtmWdth,So,n,Y,TopWdth,TopWdthCC,nCC,ChSlp"
        ),
        ["id", "gage"],
    ),
    "divide-attributes": ('divide_id,"mean.elevation","mean.slope"', ["divide_id"]),
}


def index_source(db, source):
    db.execute(
        "ATTACH DATABASE ? AS original",
        (source.resolve(strict=True).as_uri() + "?mode=ro",),
    )
    for table, (columns, indices) in TABLES.items():
        db.execute(
            f'CREATE TABLE "{table}" AS SELECT {columns} FROM original."{table}"'
        )
        for key in indices:
            db.execute(f'CREATE INDEX "{table}_{key}" ON "{table}"({key})')
    db.execute("""CREATE TABLE gauges AS SELECT DISTINCT hl_link, id, nex_id
                  FROM original.hydrolocations WHERE hl_reference='gages'""")


def upstream(db, nexus):
    """Collect complete upstream closures for each incoming face at a junction."""
    branches = {}
    for face, reach, divide, area, lake in db.execute(
        """
        WITH RECURSIVE paths(face,id) AS (
          SELECT id,id FROM flowpaths WHERE toid=?
          UNION
          SELECT p.face,f.id FROM paths p
          JOIN nexus n ON n.toid=p.id JOIN flowpaths f ON f.toid=n.id
        )
        SELECT DISTINCT p.face,p.id,f.divide_id,d.areasqkm,
               COALESCE(a.waterbodyid,a.waterbody_nex_id)
        FROM paths p JOIN flowpaths f ON f.id=p.id
        JOIN divides d ON d.divide_id=f.divide_id
        JOIN "flowpath-attributes" a ON a.id=f.id
    """,
        (nexus,),
    ):
        branches.setdefault(face, []).append((reach, divide, area, lake))
    return branches


def extract(db, gauge, area, folder):
    rows = db.execute(
        """
        SELECT DISTINCT a.id,a.gage_nex_id FROM "flowpath-attributes" a
        JOIN flowpaths f ON a.id=f.id AND a.toid=f.toid
        JOIN gauges g ON g.id=f.id AND g.nex_id=f.toid AND g.hl_link=a.gage
        WHERE a.gage=? AND a.gage_nex_id=a.toid
    """,
        (gauge,),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(f"Missing or ambiguous gauge link for {gauge}")
    tag, nexus = rows[0]
    branches = upstream(db, nexus)
    totals = {key: math.fsum(r[2] for r in values) for key, values in branches.items()}
    faces = match_branches(totals, area)
    selected = [r for face in faces for r in branches[face]]
    divides = {r[1] for r in selected}
    lakes = sorted(r[0] for r in selected if r[3] is not None)
    if len(divides) != len(selected) or tag not in branches:
        raise ValueError(f"Inconsistent upstream closure at {gauge}")
    folder.mkdir()
    db.execute("CREATE TEMP TABLE wanted(id TEXT PRIMARY KEY)")
    db.executemany("INSERT INTO wanted VALUES (?)", ((d,) for d in sorted(divides)))
    filters = {
        "flowpaths": "divide_id IN (SELECT id FROM wanted)",
        "divides": "divide_id IN (SELECT id FROM wanted)",
        "nexus": "id IN (SELECT toid FROM flowpaths WHERE divide_id IN (SELECT id FROM wanted))",
        # Preserve the original gage tag even if a sibling carries it.
        "flowpath-attributes": "id IN (SELECT id FROM flowpaths WHERE divide_id IN (SELECT id FROM wanted)) OR gage=?",
    }
    with closing(sqlite3.connect(folder / "network.sqlite")) as dst, dst:
        for name, condition in filters.items():
            columns = TABLES[name][0]
            dst.execute(f'CREATE TABLE "{name}" ({columns})')
            source = db.execute(
                f'SELECT {columns} FROM "{name}" WHERE {condition}',
                (gauge,) if "?" in condition else (),
            )
            dst.executemany(
                f'INSERT INTO "{name}" VALUES ({",".join("?" for _ in source.description)})',
                source,
            )
        dst.execute(
            "CREATE TABLE camels_branches(id TEXT PRIMARY KEY, toid TEXT, area_km2 REAL)"
        )
        dst.executemany(
            "INSERT INTO camels_branches VALUES (?,?,?)",
            ((r, nexus, a) for r, a in totals.items()),
        )
    with (folder / "attributes.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["divide_id", "mean.elevation", "mean.slope"])
        writer.writerows(
            db.execute(
                'SELECT * FROM "divide-attributes" WHERE divide_id IN (SELECT id FROM wanted) ORDER BY divide_id'
            )
        )
    db.execute("DROP TABLE temp.wanted")
    return divides, {
        "tag": tag,
        "outlet": nexus,
        "faces": " ".join(faces),
        "divides": len(divides),
        "area_km2": area,
        "lake_reaches": " ".join(lakes),
    }


def split(candidates, holdouts, footprints):
    """Give holdouts priority, including upstream and downstream overlaps."""
    if (
        not candidates
        or not holdouts
        or not all(re.fullmatch("[0-9]{8}", g) for g in candidates + holdouts)
    ):
        raise ValueError("Expected two nonempty lists of eight-digit gauge IDs")
    held = list(dict.fromkeys(holdouts))
    reserved = set().union(*(footprints[g] for g in held))
    fit = [
        g
        for g in dict.fromkeys(candidates)
        if g not in held and footprints[g].isdisjoint(reserved)
    ]
    return fit, held


def verify(case):
    study = load_study(case)
    result = {}
    for phase in ("train", "validation", "test"):
        y = study.observed[0, getattr(study, phase)]
        values = y[torch.isfinite(y)]
        if values.numel() < 2 or values.min() == values.max():
            raise ValueError(f"Insufficient {phase} observations at {case}")
        result[phase + "_hours"] = values.numel()
    result["cells"] = sum(math.ceil(x / 500) for x in study.domain.network.length_m)
    return result


def prepare(data):
    config = Config(CONFIG)
    root = config.data_dir
    raw, targets = [
        (root / f"basin_lists/list_OWP_snow_sample{s}.txt").read_text().split()
        for s in ("_train", "")
    ]
    target = data / "owp_snow"
    inventory = {}
    footprints = {}
    with (root / "camels_attributes_v2.0/camels_owp.txt").open() as stream:
        areas = {
            row["gauge_id"]: float(row["area_sqkm"])
            for row in csv.DictReader(stream, delimiter=";")
        }
    with _publish(target) as stage:
        source = data / "hydrofabric/conus_nextgen.gpkg"
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            index_source(db, source)
            for gauge in dict.fromkeys(raw + targets):
                footprints[gauge], inventory[gauge] = extract(
                    db, gauge, areas[gauge], stage / gauge
                )
        train, holdout = split(raw, targets, footprints)
        for ids, path in (
            (train, config.train_basin_file),
            (train, config.validation_basin_file),
            (holdout, config.test_basin_file),
        ):
            if ids != (CONFIG.parents[2] / path).read_text().split():
                raise ValueError(f"Review changed basin list {path}")
        manifest = {"train": {}, "holdout": {}, "epochs": config.epochs}
        cases = {}
        for g, row in inventory.items():
            role = "train" if g in train else "holdout" if g in holdout else "overlap"
            row.update(
                role=role,
                train_entries=Counter(raw)[g],
                holdout_entries=Counter(targets)[g],
                reserved_overlap=" ".join(
                    h for h in holdout if h != g and footprints[g] & footprints[h]
                ),
            )
            if role == "overlap" or row["lake_reaches"]:
                continue
            case = {
                "fabric": "network.sqlite",
                "outlet": row["outlet"],
                "attributes": "attributes.csv",
                "mapping": NGIAB_V22,
                "camels_hourly": {
                    "config": str(CONFIG),
                    "gauge_id": g,
                    "start": "2008-12-01",
                    "stop": "2013-10-01",
                },
                "train_start": "2009-01-01",
                "validation_start": "2011-10-01",
                "test_start": "2012-10-01",
            }
            cases[g] = stage / g / "case.json"
            cases[g].write_text(json.dumps(case, indent=2) + "\n")
            manifest[role][g] = str(target / g / "case.json")
        print(
            "Checking hourly weather, station identities, terrain and flow coverage",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=8) as pool:
            for g, stats in zip(cases, pool.map(verify, cases.values())):
                inventory[g].update(stats)
                print(g, stats, flush=True)
        with (stage / "inventory.csv").open("w", newline="") as stream:
            fields = list(dict.fromkeys(k for r in inventory.values() for k in r))
            writer = csv.DictWriter(
                stream, fieldnames=["gauge", *fields], lineterminator="\n"
            )
            writer.writeheader()
            for g, row in inventory.items():
                writer.writerow(dict(gauge=g, **row))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        target,
        len(manifest["train"]),
        "training and",
        len(manifest["holdout"]),
        "holdout cases",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    torch.set_num_threads(1)
    prepare(parser.parse_args().data.resolve())
