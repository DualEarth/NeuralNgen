"""Bind the regional NGIAB manifest to the fixed station registry and UTC clock."""

import csv
import json
from pathlib import Path

from verify_coastal_holdout import CLOCK, HOUR, IDENTITIES, _sha256

from neuralngen.distributed.attributes import NGIAB_V22
from neuralngen.distributed.data import load_study
from neuralngen.distributed.fabric import load_network

REGISTRY = Path(__file__).resolve().parents[1] / "configs/ngiab_regional/stations.csv"
COUNTS = {"train": 60, "reserve": 20}


def read_plan(manifest):
    """Check roles, order, file bindings and topology before reading any series."""
    raw = json.loads(manifest.read_text())
    with REGISTRY.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {role: {} for role in COUNTS}
    for row in rows:
        gauge = row["gauge"]
        case = manifest.parent / gauge / "inputs/case.json"
        expected[row["role"]][gauge] = str(case)
    if (
        len({r["gauge"] for r in rows}) != len(rows)
        or {k: len(v) for k, v in expected.items()} != COUNTS
        or raw != expected
        or any(list(raw[k]) != list(expected[k]) for k in expected)
    ):
        raise ValueError("NGIAB station roles, order or paths disagree with registry")

    seen = set()
    for row in rows:
        gauge = row["gauge"]
        path = Path(raw[row["role"]][gauge])
        cfg = json.loads(path.read_text())
        if cfg != {
            "fabric": f"{gauge}.gpkg",
            "outlet": row["outlet"],
            "mapping": NGIAB_V22,
            "forcings": "forcings.nc",
            "observations": "../observations.csv",
            **dict(
                zip(
                    ("train_start", "validation_start", "test_start"),
                    CLOCK[1:4].strftime("%Y-%m-%d"),
                )
            ),
        }:
            raise ValueError(f"Unexpected regional case for {gauge}")
        net = load_network(path.parent / cfg["fabric"], outlet=cfg["outlet"])
        ids = {x for key in IDENTITIES for x in getattr(net, key)}
        if len(net) != int(row["divides"]) or seen & ids:
            raise ValueError(f"Unexpected divide count or spatial overlap at {gauge}")
        seen.update(ids)
    # The shared scoring code uses "holdout" for a spatial reserve.
    return {"train": raw["train"], "holdout": raw["reserve"], "collection": "ngiab"}


def load_case(case):
    """Check the regional input contract before using the production reader."""
    from netCDF4 import Dataset

    path = Path(case)
    gauge = path.parents[1].name
    csv_path = path.parents[1] / "observations.csv"
    info = json.loads(csv_path.with_suffix(".json").read_text())
    cfg = json.loads(path.read_text())
    if (
        info.get("start_utc") != str(CLOCK[0].date())
        or info.get("stop_exclusive_utc") != str(CLOCK[-1].date())
        or info.get("parameter_code") != "00060"
        or info.get("output_units") != "m^3/s"
        or set(info["gauges"]) != {gauge}
        or info["gauges"][gauge]["location_id"] != cfg["outlet"]
        or info["csv_sha256"] != _sha256(csv_path)
    ):
        raise ValueError(f"USGS record or outlet changed at {gauge}")
    with Dataset(path.parent / cfg["forcings"]) as ds:
        if getattr(ds, "neuralngen_interval", "") != "UTC hour start":
            raise ValueError(f"Expected UTC hour start weather at {gauge}")
    study = load_study(path)
    times = study.domain.times
    edges = [0, study.train.start, study.validation.start, study.test.start]
    if (
        list(times[edges]) + [times[-1] + HOUR] != list(CLOCK)
        or [g.location_id for g in study.gauges] != [cfg["outlet"]]
        or study.camels_source is not None
    ):
        raise ValueError(f"Unexpected NGIAB clock, outlet or weather at {gauge}")
    # Reapply the collection threshold only on the two periods used to fit
    # and select a checkpoint. Missing hours remain masked by the reader.
    for period in ("train", "validation"):
        values = study.observed[0, getattr(study, period)]
        valid = values[values.isfinite()]
        if len(valid) < 0.8 * len(values) or valid.min() == valid.max():
            raise ValueError(f"Insufficient {period} discharge record at {gauge}")
    # A copied basin mean can occupy separate rows in a valid NetCDF file.
    # Require evidence of spatial variation in each field before validation.
    weather = study.domain.forcing[:, study.train]
    if not (weather[1:] != weather[:1]).any(dim=0).any(dim=0).all():
        raise ValueError(f"Missing spatial weather variation at {gauge}")
    return study
