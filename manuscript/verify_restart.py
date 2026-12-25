"""Check restart and test-period independence on the regional CPU fixture.

Run from the repository root with the project's test dependencies installed.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONPATH=src python -B manuscript/verify_restart.py

The checked-in fixture generates two basins, four divides and three gauges.
Each fit uses 2 warm-up hours, 8 training hours, 4 validation hours and 2
test hours. A temporary three-hour window limit exercises three optimizer
updates per epoch. All training artifacts live in a temporary directory.
"""

import csv
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from neuralngen.distributed import training
from neuralngen.distributed.data import load_study

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "test_distributed_regional.py"
OUTPUT = ROOT / "manuscript" / "data" / "restart.csv"


def fit(cases, run, restart, perturb):
    studies = [load_study(case) for case in cases]
    for study in studies:
        edges = (
            study.train.start,
            study.validation.start,
            study.test.start,
            study.test.stop,
        )
        if edges != (2, 10, 14, 16):
            raise ValueError(f"Unexpected fixture split {edges}")
        if perturb:
            # Test discharge in m3/s, precipitation in mm/h and temperature in K.
            study.observed[:, study.test] += 100
            study.domain.forcing[:, study.test] += 25
    if restart:
        training.train(studies, run, epochs=1, device="cpu")
    selected = training.train(studies, run, epochs=2, resume=restart, device="cpu")
    state = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    if [row["updates"] for row in state["history"]] != [3, 3]:
        raise AssertionError("Expected three optimizer steps in each epoch")
    return state, selected.parent


def compare(reference, actual):
    expected, folder = reference
    observed, selected = actual
    checks = {}
    for key in ("model", "best_model", "optimizer", "rng"):
        torch.testing.assert_close(expected[key], observed[key], rtol=0, atol=0)
        checks[f"{key}_equal"] = True
    for key in ("fingerprint", "best_epoch", "best_loss"):
        if expected[key] != observed[key]:
            raise AssertionError(f"Changed checkpoint field {key}")
        checks[f"{key}_equal"] = True
    for field in ("predictions", "metrics", "divides"):
        file = f"validation_{field}.csv"
        if (folder / file).read_bytes() != (selected / file).read_bytes():
            raise AssertionError(f"Changed validation artifact {file}")
        checks[f"validation_{field}_identical"] = True
    return checks


def main():
    torch.set_num_threads(1)
    rows = []
    with TemporaryDirectory() as temp, patch.object(training, "CHUNK_HOURS", 3):
        root = Path(temp)
        cases = runpy.run_path(str(FIXTURE))["cases"].__wrapped__(root)
        for restart, perturb in [
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ]:
            result = fit(cases, root / f"run-{len(rows)}", restart, perturb)
            if not rows:
                reference = result
            state, _ = result
            rows.append(
                {
                    "restart_after_epoch_1": restart,
                    "perturb_test_data": perturb,
                    "updates": sum(row["updates"] for row in state["history"]),
                    "selected_epoch": state["best_epoch"],
                    "validation_loss": state["best_loss"],
                    **compare(reference, result),
                }
            )
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"All three comparisons passed. Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
