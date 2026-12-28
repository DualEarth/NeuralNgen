"""Summarize spatial variation in the released hourly divide series offline."""

import csv
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

BASE = Path("/data/ngen/regional")
HOURS = 50_400


def summarize(row):
    gauge = row["gauge"]
    root = BASE / gauge / "inputs"
    n = int(row["divides"])
    result = {
        "gauge": gauge,
        "role": row["role"],
        "divides": n,
        "faces": int(row["terminal_faces"]),
    }
    with Dataset(root / "forcings.nc") as ds:
        if len(set(ds["ids"][:])) != n:
            raise ValueError(f"Unexpected weather identifiers at {gauge}")
        for key, field, unit in (
            ("APCP_surface", "precip", "mm"),
            ("TMP_2maboveground", "temperature", "K"),
        ):
            x = ds[key][:]
            if (
                x.shape != (n, HOURS)
                or np.ma.is_masked(x)
                or not np.isfinite(x).all()
                or x.min() < 0
            ):
                raise ValueError(f"Invalid {key} at {gauge}")
            low, high = x.min(axis=0), x.max(axis=0)
            changed = int(np.count_nonzero(low != high))
            if changed == 0:
                raise ValueError(f"Uniform {key} throughout the record at {gauge}")
            result[f"min_{field}_{unit}"] = float(low.min())
            result[f"max_{field}_{unit}"] = float(high.max())
            result[f"spatial_{field}_hours"] = changed
    return result


def main():
    with (BASE / "inventory.csv").open() as stream:
        rows = [summarize(row) for row in csv.DictReader(stream)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
