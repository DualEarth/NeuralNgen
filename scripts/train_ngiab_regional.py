"""Fit one persistent OWP LSTM on local NGIAB weather, then score the reserve."""

import argparse
import fcntl
from pathlib import Path

import torch
from ngiab_cases import load_case, read_plan
from owp_regional import train_regional
from score_owp_snow import score, verified_summary
from train_owp_snow import _pin_split

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("/data/ngen/regional/manifest.json")
RUN = ROOT / "runs/ngiab_regional_v1"


def run(manifest, directory, *, prepare_only=False, device="cuda"):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read_plan(manifest)
        _pin_split(directory, plan)
        if prepare_only and (directory / "passes.csv").exists():
            raise ValueError(
                "This run has already started fitting. Resume without --prepare."
            )
        if (directory / "holdout").exists():
            print("Verifying completed regional results", flush=True)
            summary = verified_summary(manifest, directory, plan)
        else:
            print(
                f"Reading {len(plan['train'])} source cases with per-divide AORC. "
                f"Reserving {len(plan['holdout'])} watersheds for frozen scoring.",
                flush=True,
            )
            studies = [load_case(path) for path in plan["train"].values()]
            selected = train_regional(
                studies, directory, device=device, prepare_only=prepare_only
            )
            if prepare_only:
                print("Hydraulic responses ready. No optimizer steps requested.")
                return
            del studies
            print("Frozen model", selected, flush=True)
            summary = score(
                manifest, directory, torch.device(device).type, expected_plan=plan
            )
        print(summary.to_string(), flush=True)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Cache hydraulic responses only"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(MANIFEST, RUN, prepare_only=args.prepare)
