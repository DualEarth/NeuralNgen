"""Build data/routing.csv from 72-hour channel sensitivity checks.

Run with the project's CUDA environment to repeat the four experiments, or
use --from-dir /tmp to read existing ms-verify-{basin}-{device}.json files.
The latter only requires the Python standard library.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "manuscript" / "data" / "routing.csv"
OUTLETS = {"carmel": "wb-3326500", "arroyo_seco": "nex-3333054"}
TERMINALS = {
    "carmel": {"wb-3326500"},
    "arroyo_seco": {"wb-3333059", "wb-3333060", "wb-3333053"},
}
DIRECTIONS = ("amplitude", "second_storm", "spatial")
EPSILONS = (1e-3, 1e-5)


def run_check(basin, device, path):
    fabric = Path("/data/ngen") / basin / "inputs" / f"{basin}.gpkg"
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-B",
            "scripts/verify_channel_gradients.py",
            str(fabric),
            OUTLETS[basin],
            str(path),
            "--hours",
            "72",
            "--device",
            device,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )


def read_rows(basin, device, path):
    report = json.loads(path.read_text(encoding="utf-8"))
    tests = report["tests"]
    if report["device"] != device or report["hours"] != 72:
        raise ValueError(f"Expected a 72-hour {device} report in {path}")
    if set(report["terminal_reaches"]) != TERMINALS[basin]:
        raise ValueError(f"Unexpected terminal reaches for {basin} in {path}")
    if set(tests) != set(DIRECTIONS):
        raise ValueError(f"Unexpected perturbation directions in {path}")
    for direction in DIRECTIONS:
        trials = sorted(tests[direction], key=lambda x: -x["epsilon"])
        if tuple(row["epsilon"] for row in trials) != EPSILONS:
            raise ValueError(f"Unexpected perturbation sizes in {path} for {direction}")
        for trial in trials:
            plus, minus = trial["steps"]
            yield {
                "basin": basin,
                "device": device,
                "direction": direction,
                "epsilon": trial["epsilon"],
                "outlet": OUTLETS[basin],
                "terminal_reaches": "|".join(report["terminal_reaches"]),
                "hours": report["hours"],
                "reaches": report["reaches"],
                "cells": report["cells"],
                "steps": report["steps"],
                "reaches_with_gradient": report["reaches_with_gradient"],
                "max_abs_balance_m3": report["max_abs_balance_m3"],
                "peak_m3s": report["peak_m3s"],
                "fixed_clock": trial["fixed_clock"],
                "finite_difference": trial["finite_difference"],
                "relative_error": trial["relative_error"],
                "steps_plus": plus,
                "steps_minus": minus,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir", type=Path, help="Read saved reports from this directory"
    )
    args = parser.parse_args()
    rows = []
    source = nullcontext(args.from_dir) if args.from_dir else TemporaryDirectory()
    with source as directory:
        for basin in OUTLETS:
            for device in ("cpu", "cuda"):
                path = Path(directory) / f"ms-verify-{basin}-{device}.json"
                if args.from_dir is None:
                    run_check(basin, device, path)
                rows.extend(read_rows(basin, device, path))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
