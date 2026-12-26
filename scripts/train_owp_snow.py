"""Train once on the lake-free OWP sample and score the fixed spatial holdout."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from score_owp_snow import score

from neuralngen.distributed.data import load_routing_domain, load_study
from neuralngen.distributed.training import _write_json, train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/owp_snow"


def check_split(plan):
    # Validate the original station roles before any fitting. No held-out
    # forcing or discharge is needed to check upstream closures.
    roles = {}
    for role, n in (("train", 41), ("holdout", 26)):
        allowed = set((CONFIG / f"{role}.txt").read_text().split())
        if len(plan[role]) != n or not set(plan[role]) <= allowed:
            raise ValueError(f"Unexpected {role} stations")
        keys = set()
        for gauge, case in plan[role].items():
            if json.loads(Path(case).read_text())["camels_hourly"]["gauge_id"] != gauge:
                raise ValueError(f"Mismatched case for {gauge}")
            net = load_routing_domain(case).network
            keys.update(net.divide_ids + net.nexus_ids + net.reach_ids)
        roles[role] = keys
    if (
        roles["train"] & roles["holdout"]
        or plan["train"].keys() & plan["holdout"].keys()
    ):
        raise ValueError("Spatial overlap between training and holdout")
    if plan["epochs"] != 30:
        raise ValueError("Expected 30 epochs")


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


def run(manifest, directory):
    plan = json.loads(manifest.read_text())
    check_split(plan)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "holdout").exists():
            raise FileExistsError(directory / "holdout")
        _pin_split(directory, plan)
        print("Training inputs checked. Reading 41 CAMELS time series.", flush=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            studies = list(pool.map(load_study, plan["train"].values()))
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
    parser.add_argument(
        "directory", type=Path, nargs="?", default=ROOT / "runs/owp_snow_distributed_v9"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.manifest.resolve(), args.directory.resolve())
