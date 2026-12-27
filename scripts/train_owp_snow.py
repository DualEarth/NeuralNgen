"""Train once on the lake-free OWP sample and score the fixed spatial holdout."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from score_owp_snow import check_manifest_epochs, score, verified_summary

from neuralngen.distributed.data import load_routing_domain, load_study
from neuralngen.distributed.training import _write_json, train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/owp_snow"


def check_split(plan, *, regional=False):
    # Validate the original station roles before any fitting. No held-out
    # forcing or discharge is needed to check upstream closures.
    check_manifest_epochs(plan)
    roles = {}
    for role, n in (("train", 41), ("holdout", 26)):
        allowed = set((CONFIG / f"{role}.txt").read_text().split())
        if len(plan[role]) != n or not set(plan[role]) <= allowed:
            raise ValueError(f"Unexpected {role} stations")
        keys = set()
        for gauge, case in plan[role].items():
            cfg = json.loads(Path(case).read_text())
            if regional:
                from owp_archive import case_clock

                case_clock(cfg, holdout=role == "holdout")
            if cfg["camels_hourly"]["gauge_id"] != gauge:
                raise ValueError(f"Mismatched case for {gauge}")
            net = load_routing_domain(case).network
            keys.update(net.divide_ids + net.nexus_ids + net.reach_ids)
        roles[role] = keys
    if (
        roles["train"] & roles["holdout"]
        or plan["train"].keys() & plan["holdout"].keys()
    ):
        raise ValueError("Spatial overlap between training and holdout")


def _pin_split(directory, plan):
    """Freeze station roles before fitting, including across launcher restarts."""
    path = directory.with_name(directory.name + ".split.json")
    split = {role: list(plan[role]) for role in ("train", "holdout")}
    if path.exists():
        if json.loads(path.read_text()) != split:
            raise ValueError("Training or holdout station order changed since launch")
    elif (directory / "latest.pt").exists():
        raise ValueError(f"Cannot verify original station roles without {path}")
    else:
        _write_json(path, split)


def run(manifest, directory, *, response=False, regional=False):
    if response and regional:
        raise ValueError("Choose a single OWP training procedure")
    if regional:
        from owp_archive import load_archive
        from owp_regional import train_regional
    plan = json.loads(manifest.read_text())
    check_split(plan, regional=regional)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "holdout").exists() and not regional:
            raise FileExistsError(directory / "holdout")
        _pin_split(directory, plan)
        if (directory / "holdout").exists():
            summary = verified_summary(manifest, directory, plan)
            print(f"Verified completed run in {directory}", flush=True)
            print(summary.to_string(), flush=True)
            return
        print("Training inputs checked. Reading 41 CAMELS time series.", flush=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            studies = list(
                pool.map(
                    load_archive if regional else load_study, plan["train"].values()
                )
            )
        if regional:
            selected = train_regional(studies, directory)
        elif response:
            from owp_response import train_response

            selected = train_response(studies, directory)
        else:
            selected = train(
                studies,
                directory,
                epochs=plan["epochs"],
                device="cuda",
                pretrain=True,
                resume=(directory / "latest.pt").is_file(),
            )
        print("Frozen model", selected, flush=True)
        study = json.loads((directory / "study.json").read_text())
        device = torch.device(study["routing_device"]).type
        metrics = score(manifest, directory, device, expected_plan=plan)
        print(metrics.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=Path("/data/ngen/owp_snow/manifest.json"),
    )
    parser.add_argument("directory", type=Path, nargs="?")
    method = parser.add_mutually_exclusive_group()
    method.add_argument(
        "--regional",
        action="store_true",
        help="Use ten years of chronological training with a hydraulic response per divide",
    )
    method.add_argument(
        "--response",
        action="store_true",
        help="Use the two-stage regional runoff schedule",
    )
    args = parser.parse_args()
    if args.directory is None:
        version = "v11" if args.regional else "v10" if args.response else "v9"
        args.directory = ROOT / f"runs/owp_snow_distributed_{version}"
    torch.set_num_threads(1)
    run(
        args.manifest.resolve(),
        args.directory.resolve(),
        response=args.response,
        regional=args.regional,
    )
