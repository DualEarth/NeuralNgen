"""Recheck the 30 additional NGIAB cases offline and publish verification tables."""

import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[2] / "configs"
DATA = Path("/data/ngen/regional_additional")
sys.path.insert(0, str(HERE.parent))
from ngiab_regional import audit_discharge, audit_weather


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def inputs(data, registry, original):
    stations = rows(registry)
    gauges = {s["gauge"] for s in stations}
    if (
        len(stations) != 30
        or len(gauges) != 30
        or any(not re.fullmatch("[0-9]{8}", g) for g in gauges)
    ):
        raise ValueError("Expected 30 distinct eight-digit station IDs")
    if any(s["role"] != "unassigned" for s in stations):
        raise ValueError("All additional stations must be unassigned")
    overlap = gauges.intersection(s["gauge"] for s in rows(original))
    if overlap:
        raise ValueError(f"Already in the original registry: {sorted(overlap)}")

    cases = {g: str(data / g / "inputs/case.json") for g in gauges}
    if json.loads((data / "manifest.json").read_text()) != {"unassigned": cases}:
        raise ValueError("Manifest must contain exactly the 30 registered cases")
    inventory = rows(data / "inventory.csv")
    fields = ("gauge", "role", "outlet", "divides", "regime")
    if len(inventory) != len(stations) or any(
        item[k] != station[k]
        for station, item in zip(stations, inventory)
        for k in fields
    ):
        raise ValueError("Inventory and station registry differ")
    for station in stations:
        gauge = station["gauge"]
        case = json.loads(Path(cases[gauge]).read_text())
        if (
            case["outlet"] != station["outlet"]
            or case["forcings"] != "forcings.nc"
            or case["observations"] != "../observations.csv"
        ):
            raise ValueError(f"Unexpected outlet or input paths at {gauge}")
    return inventory, cases


def check_alignment(directory):
    """Verify the two different AORC timestamp conventions at every divide."""
    seconds = int(audit_discharge.START.timestamp()) + 3600 * np.arange(
        audit_discharge.HOURS + 1
    )
    with Dataset(directory / "aorc_hour_ending.nc") as raw, Dataset(
        directory / "forcings.nc"
    ) as aligned:
        if aligned.neuralngen_interval != "UTC hour start" or not np.array_equal(
            raw["ids"][:], aligned["ids"][:]
        ):
            raise ValueError(f"Incorrect interval or divide order in {directory}")
        for ds, stamps in ((raw, seconds), (aligned, seconds[:-1])):
            clock = ds["Time"]
            if (
                clock.units != "seconds since 1970-01-01 00:00:00"
                or np.ma.is_masked(clock[:])
                or not np.array_equal(clock[:], stamps)
            ):
                raise ValueError(f"Incorrect UTC hours in {ds.filepath()}")
        for name, offset, raw_unit, unit in (
            ("APCP_surface", 1, "kg/m^2", "mm"),
            ("TMP_2maboveground", 0, "K", "K"),
        ):
            source = raw[name][:, offset : offset + audit_discharge.HOURS]
            if (
                raw[name].units != raw_unit
                or aligned[name].units != unit
                or np.ma.is_masked(source)
                or not np.array_equal(aligned[name][:], source)
            ):
                raise ValueError(f"Incorrect {name} alignment or units in {directory}")


def write_table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def audit(data, registry, original, output):
    inventory, cases = inputs(data, registry, original)
    jobs = [(r["role"], r["gauge"], cases[r["gauge"]]) for r in inventory]
    with ProcessPoolExecutor(4) as pool:
        discharge = list(pool.map(audit_discharge.verify_gauge, jobs))

    weather = []
    previous = audit_weather.BASE
    try:
        audit_weather.BASE = data
        for item in inventory:
            check_alignment(data / item["gauge"] / "inputs")
            weather.append(audit_weather.summarize(item))
    finally:
        audit_weather.BASE = previous

    with TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)
        write_table(stage / "discharge_check.csv", discharge)
        write_table(stage / "weather.csv", weather)
        write_table(stage / "inventory.csv", inventory)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(
        f"Verified {len(weather)} watersheds and {sum(r['divides'] for r in weather)} divides."
    )
    print(f"Complete discharge hours: {sum(r['complete_hours'] for r in discharge):,}")


if __name__ == "__main__":
    audit(
        DATA,
        CONFIG / "ngiab_additional/stations.csv",
        CONFIG / "ngiab_regional/stations.csv",
        HERE,
    )
