"""Check cached USGS pages and rebuild hourly discharge without pandas.

Read a complete regional manifest and emit one result per gauge on stdout.
Dates are UTC. Raw files and published inputs remain untouched.
"""

import csv
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path("/data/ngen/regional")
START = datetime(2018, 9, 1, tzinfo=timezone.utc)
HOURS = 50_400


def verify_gauge(item):
    role, gauge, case = item
    root = Path(case).parents[1]
    location = json.loads(Path(case).read_text())["outlet"]
    metadata = json.loads((root / "observations.json").read_text())["gauges"][gauge]
    slots = [None] * (4 * HOURS)
    expected = {
        "monitoring_location_id": f"USGS-{gauge}",
        "parameter_code": "00060",
        "statistic_id": "00011",
        "unit_of_measure": "ft^3/s",
    }
    extra = 0
    for source in metadata["sources"]:
        path = root / source["raw_file"]
        raw = gzip.decompress(path.read_bytes())
        if hashlib.sha256(raw).hexdigest() != source["response_sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        data = json.loads(raw)
        del raw
        for feature in data["features"]:
            f = feature["properties"]
            if any(f[key] != value for key, value in expected.items()):
                raise ValueError(f"Incorrect observation metadata in {path}")
            t = datetime.fromisoformat(f["time"].replace("Z", "+00:00"))
            index, remainder = divmod(t - START, timedelta(minutes=15))
            if not 0 <= index < len(slots):
                continue
            if remainder:
                extra += 1
                continue
            if slots[index] is not None:
                raise ValueError(f"Duplicate sample at {gauge} {t}")
            try:
                q = float(f["value"])
            except (ValueError, TypeError):
                q = math.nan
            if (
                f["approval_status"] != "Approved"
                or f.get("qualifier") is not None
                or q < 0
                or not math.isfinite(q)
            ):
                q = math.nan
            slots[index] = q
        del data
    complete = count = 0
    max_error = 0.0
    with (root / "observations.csv").open() as stream:
        for k, row in enumerate(csv.DictReader(stream)):
            stamp = (START + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if row["time"] != stamp or row["location_id"] != location:
                raise ValueError(f"Incorrect station or timestamp at {gauge} {stamp}")
            count += 1
            values = slots[4 * k : 4 * k + 4]
            valid = len(values) == 4 and all(
                x is not None and math.isfinite(x) for x in values
            )
            if bool(row["discharge_m3s"]) != valid:
                raise ValueError(f"Missing value mask changed at {gauge} {stamp}")
            if valid:
                complete += 1
                ref = math.fsum(values) * 0.028316846592 / 4
                observed = float(row["discharge_m3s"])
                if not math.isclose(ref, observed, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Hour differs at {gauge} {stamp}")
                max_error = max(max_error, abs(ref - observed))
    if count != HOURS or complete != metadata["complete_hours"]:
        raise ValueError(f"Inconsistent hour count at {gauge}")
    return {
        "gauge": gauge,
        "role": role,
        "source_pages": len(metadata["sources"]),
        "off_grid_samples": extra,
        "complete_hours": complete,
        "missing_hours": count - complete,
        "max_abs_difference_m3s": f"{max_error:.8g}",
    }


def main():
    plan = json.loads((BASE / "manifest.json").read_text())
    records = [
        (role, gauge, path)
        for role, sites in plan.items()
        for gauge, path in sites.items()
    ]
    if not records or len({g for _, g, _ in records}) != len(records):
        raise ValueError("Expected one manifest record per gauge")
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(verify_gauge, records))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=results[0].keys(), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
