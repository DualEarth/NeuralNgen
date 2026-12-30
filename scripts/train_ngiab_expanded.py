"""Run the reviewed NGIAB workflow with 60 original and 30 additional sources."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

import ngiab_cases
import torch
import train_ngiab_regional

from neuralngen.distributed.__main__ import _publish

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
DATA = Path("/data/ngen")
RUN = ROOT / "runs/ngiab_regional_v2"
ORIGINAL, ADDITIONAL, RESERVE = 60, 30, 20


def _collection(folder, registry, counts):
    """Check source assignments and the actual case paths before combining them."""
    with registry.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {role: {} for role in counts}
    for row in rows:
        gauge, role = row["gauge"], row["role"]
        if role not in expected or not re.fullmatch("[0-9]{8}", gauge):
            raise ValueError(f"Unexpected station or role in {registry}")
        expected[role][gauge] = str(folder / gauge / "inputs/case.json")
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        len(rows) != sum(counts.values())
        or {key: len(group) for key, group in expected.items()} != counts
        or manifest != expected
        or any(list(manifest[k]) != list(expected[k]) for k in counts)
    ):
        raise ValueError(f"Station roles, order or paths disagree with {registry}")
    return rows


def _inputs(data, directory):
    """Build a run-specific view with the original reader's one-directory layout."""
    original = data / "regional"
    additional = data / "regional_additional"
    rows = _collection(
        original,
        CONFIG / "ngiab_regional/stations.csv",
        {"train": ORIGINAL, "reserve": RESERVE},
    )
    new = _collection(
        additional,
        CONFIG / "ngiab_additional/stations.csv",
        {"unassigned": ADDITIONAL},
    )
    targets = {r["gauge"]: original / r["gauge"] for r in rows}
    targets.update({r["gauge"]: additional / r["gauge"] for r in new})
    train = [r for r in rows if r["role"] == "train"]
    train.extend(dict(r, role="train") for r in new)
    reserve = [r for r in rows if r["role"] == "reserve"]
    split = {
        "train": [r["gauge"] for r in train],
        "holdout": [r["gauge"] for r in reserve],
    }
    if len(targets) != len(rows) + len(new) or split != json.loads(
        (CONFIG / "ngiab_regional_v2/split.json").read_text()
    ):
        raise ValueError("Duplicate station or change to the expanded split")

    view = directory.with_name(directory.name + ".inputs")
    manifest = {
        role: {r["gauge"]: str(view / r["gauge"] / "inputs/case.json") for r in group}
        for role, group in (("train", train), ("reserve", reserve))
    }
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["gauge", "outlet", "divides", "role"],
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(train + reserve)
    files = {
        "stations.csv": buffer.getvalue(),
        "manifest.json": json.dumps(manifest, indent=2) + "\n",
    }
    if not view.exists():
        with _publish(view) as stage:
            for gauge, target in targets.items():
                (stage / gauge).symlink_to(target, target_is_directory=True)
            for name, content in files.items():
                (stage / name).write_text(content)
    for name, content in files.items():
        if (view / name).read_bytes() != content.encode():
            raise ValueError(f"Expanded run input changed: {name}")
    for gauge, target in targets.items():
        link = view / gauge
        if not link.is_symlink() or link.resolve(strict=True) != target.resolve(
            strict=True
        ):
            raise ValueError(f"Unexpected case link for {gauge}")
    return view


def run(data, directory, *, prepare_only=False, device="cuda"):
    view = _inputs(data.resolve(), directory.resolve())
    # Training and frozen scoring both consult the same module-level registry.
    # Scope the expanded configuration to this invocation, including on failure.
    previous = ngiab_cases.REGISTRY, ngiab_cases.COUNTS
    try:
        ngiab_cases.REGISTRY = view / "stations.csv"
        ngiab_cases.COUNTS = {"train": ORIGINAL + ADDITIONAL, "reserve": RESERVE}
        return train_ngiab_regional.run(
            view / "manifest.json", directory, prepare_only=prepare_only, device=device
        )
    finally:
        ngiab_cases.REGISTRY, ngiab_cases.COUNTS = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Only prepare hydraulics"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(DATA, RUN, prepare_only=args.prepare)
