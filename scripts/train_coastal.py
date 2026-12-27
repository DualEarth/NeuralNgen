"""Train and test disjoint coastal networks in a predeclared order.

Run from the NeuralNgen checkout. Each fit starts from scratch, or resumes
the exact same cases from its own checkpoint. Failed holdouts join the
next fit. The selected model is frozen before scoring each new basin.
Exit status 0 means a station passed. Status 3 means all planned tests
completed and none passed. Errors in training or evaluation stop the driver.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/coastal/plan.json"
PHASE_HOURS = {"train": 35064, "validation": 8760, "test": 5856}
EXHAUSTED = 3
# The two-epoch source-only scale comparison used the original 12 basins.
# Subsequent fits switch the training scale after the same checkpoint.
POOLED_DEPTH_AFTER = 22


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rounds(plan):
    inputs = list(plan["initial"])
    candidates = plan["holdouts"]
    all_cases = inputs + plan["additional"] + candidates
    if len(set(all_cases)) != len(all_cases) or not candidates:
        raise ValueError("Each basin must have one distinct role")
    if plan["epochs"] < 30:
        raise ValueError("Coastal fits require at least 30 epochs")
    for number, target in enumerate(candidates, 1):
        yield tuple(inputs), target
        inputs.append(target)
        if number == 1:
            inputs.extend(plan["additional"])


def case(root, key):
    basin = root / "coastal" / key if key.isdecimal() else root / key
    return basin / "inputs/case.json"


def score(output, gauge, plan):
    with (output / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    periods = {r["period"]: r for r in rows}
    expected = {**PHASE_HOURS, "full": sum(PHASE_HOURS.values())}
    if (
        len(rows) != len(expected)
        or periods.keys() != expected.keys()
        or any(r["usgs_id"] != gauge for r in rows)
    ):
        raise ValueError("Expected one result per period for the reserved station")
    # Apply the preparation screen again before accepting a pass or failure.
    for name, hours in expected.items():
        row = periods[name]
        if (
            row["status"] != "ok"
            or int(row["hours"]) != hours
            or not 0.8 * hours <= int(row["valid"]) <= hours
        ):
            raise ValueError(f"Invalid record or insufficient coverage for {name}")
        if not all(math.isfinite(float(row[k])) for k in ("nse", "volume_bias_pct")):
            raise ValueError(f"Nonfinite transfer score for {name}")
    row = periods["full"]
    if int(row["valid"]) != sum(int(periods[p]["valid"]) for p in PHASE_HOURS):
        raise ValueError("Valid hours disagree across periods")
    nse, bias = float(row["nse"]), float(row["volume_bias_pct"])
    passed = (
        nse >= plan["minimum_nse"]
        and abs(bias) <= plan["maximum_absolute_volume_bias_pct"]
    )
    return {
        "gauge": gauge,
        "valid": int(row["valid"]),
        "nse": nse,
        "volume_bias_pct": bias,
        "passed": passed,
    }


def run_command(command, log):
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src") + os.pathsep + os.getenv("PYTHONPATH", ""),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with log.open("a") as stream:
        subprocess.run(
            [sys.executable, "-u", *command],
            env=env,
            cwd=ROOT,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )


def train(run, cases, epochs, pooled_depth_after=None):
    # Even a completed run passes through the trainer's fingerprint check on
    # recovery. The trainer also validates the export against the checkpoint.
    command = [
        "-m",
        "neuralngen.distributed",
        "train",
        *cases,
        run,
        "--device",
        "cuda",
        "--epochs",
        str(epochs),
    ]
    if pooled_depth_after is not None:
        command.extend(["--pooled-depth-after", str(pooled_depth_after)])
    if (run / "latest.pt").is_file():
        command.append("--resume")
    run_command(command, run.with_suffix(".log"))
    with (run / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    if [int(row["epoch"]) for row in history] != list(range(1, epochs + 1)):
        raise ValueError("Incomplete or out-of-order training record")
    if any(row["routing_device"].split(":")[0] != "cuda" for row in history):
        raise ValueError("Coastal training requires CUDA routing in each epoch")
    if pooled_depth_after is not None:
        for row in history:
            scale = (
                "pooled_depth" if int(row["epoch"]) > pooled_depth_after else "gauge"
            )
            if row.get("training_scale") != scale:
                raise ValueError("Training residual schedule disagrees with protocol")
    best = read(run / "best.json")
    if best["epoch"] != int(
        min(history, key=lambda r: float(r["validation_loss"]))["epoch"]
    ):
        raise ValueError("Selected checkpoint and validation record disagree")
    return best


def confirm_output(run, target, output, best):
    record = read(output / "provenance.json")
    study = read(run / "study.json")
    if (
        record["best"] != best
        or Path(record["run"]) != run.resolve()
        or Path(record["case"]) != target.resolve()
        or record["fit_signature"] != study["fingerprint"]
        or study["routing_device"].split(":")[0] != "cuda"
        or record["routing_device"] != "cuda"
    ):
        raise ValueError("Existing transfer record does not match the frozen fit")
    if str(target.resolve()) not in record["input_sha256"]:
        raise ValueError("Missing transfer input digest")
    for path, digest in record["input_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Transfer input changed at {path}")
    for name in ("metrics.csv", "predictions.csv"):
        digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
        if record.get("output_sha256", {}).get(name) != digest:
            raise ValueError(f"Transfer output changed at {name}")


def schedule(plan, data, runs):
    for i, (inputs, gauge) in enumerate(rounds(plan), 1):
        name = "coast_30_pair" if i == 1 else f"coast_30_round_{i:02d}"
        run = runs / name
        target = case(data, gauge)
        path = run / "decision.json"
        previous = read(path) if path.exists() else None
        rule = plan
        if previous is not None:
            # A study may close before using its last reserves. Preserve the
            # saved declaration and require identical order on the common prefix.
            rule = previous["rule"]
            count = min(len(rule["holdouts"]), len(plan["holdouts"]))
            if (
                count < i
                or rule["holdouts"][:count] != plan["holdouts"][:count]
                or rule != dict(plan, holdouts=rule["holdouts"])
            ):
                raise ValueError(f"Changed plan for round {i}")
        print(f"Round {i}, training on {inputs}, reserving {gauge}", flush=True)
        switch = POOLED_DEPTH_AFTER if i >= 3 else None
        best = train(run, [case(data, key) for key in inputs], plan["epochs"], switch)
        output = run / ("transfer-" + gauge)
        if not output.exists():
            run_command(
                [
                    ROOT / "scripts/verify_coastal_holdout.py",
                    "--run",
                    run,
                    "--case",
                    target,
                    "--output",
                    output,
                    "--device",
                    "cuda",
                ],
                run / "transfer.log",
            )
        confirm_output(run, target, output, best)
        decision = score(output, gauge, plan)
        decision.update(epoch=best["epoch"], training=list(inputs), rule=rule)
        if switch is not None:
            decision["pooled_depth_after"] = switch
        if previous is not None and previous != decision:
            raise ValueError(f"Changed decision for {gauge}, review previous record")
        if previous is None:
            with TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp) / path.name
                staged.write_text(
                    json.dumps(decision, indent=2, allow_nan=False) + "\n"
                )
                os.link(staged, path)
        print(json.dumps(decision), flush=True)
        if decision["passed"]:
            return 0
    print(json.dumps({"outcome": "holdouts_exhausted", "holdouts": plan["holdouts"]}))
    return EXHAUSTED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    runs.mkdir(exist_ok=True, parents=True)
    with (runs / ".coastal.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Coastal driver already running in {runs}") from exc
        return schedule(read(PLAN), args.data.resolve(), runs)


if __name__ == "__main__":
    raise SystemExit(main())
