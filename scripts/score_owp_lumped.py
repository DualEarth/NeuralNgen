"""Select a lumped OWP checkpoint on fitting gauges, then score the holdouts once."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from neuralngen import Config, HourlyCamelsDataset, NgenLSTM
from neuralngen.dataset.basedataset import basin_ids
from neuralngen.training.basetrainer import _weight_digest
from neuralngen.utils.performance_measures import nse
from neuralngen.validate import evaluate

TARGET = "QObs(mm/h)"
MIN_NSE = 0.5
MAX_BIAS = 25.0
START = pd.Timestamp("2009-01-01")
WY2013 = pd.Timestamp("2012-10-01")
STOP = pd.Timestamp("2013-10-01")


def select_epoch(run, train):
    """Require the same complete set of fitting gauges at every epoch."""
    medians = []
    for epoch in range(1, 31):
        path = run / f"validation_epoch{epoch:03d}.csv"
        frame = pd.read_csv(path, dtype={"basin": str}, float_precision="round_trip")
        if (
            sorted(frame.basin) != sorted(train)
            or not frame.target.eq(TARGET).all()
            or not frame.status.eq("ok").all()
            or not np.isfinite(frame.nse).all()
        ):
            raise ValueError(f"Incomplete or unexpected validation scores in {path}")
        medians.append(float(frame.nse.median()))
    # argmax chooses the earliest maximum.
    return int(np.argmax(medians)) + 1, medians


def metrics(part):
    obs = part.observed.to_numpy(dtype=float)
    pred = part.predicted.to_numpy(dtype=float)
    valid = np.isfinite(obs) & np.isfinite(pred)
    y, p = obs[valid], pred[valid]
    score = nse(y, p)
    bias = 100 * (p - y).sum() / y.sum() if y.sum() > 0 else np.nan
    status = "ok"
    if not np.isfinite(pred).all():
        status = "nonfinite prediction"
    elif not len(y):
        status = "missing observations"
    elif not np.isfinite(bias):
        status = "zero observed volume"
    elif not np.isfinite(score):
        status = "undefined NSE"
    return {
        "hours": len(part),
        "valid": len(y),
        "nse": score,
        "volume_bias_pct": bias,
        "status": status,
        "passed": status == "ok" and score >= MIN_NSE and abs(bias) <= MAX_BIAS,
    }


def score(run):
    """Lock the run through publication to prevent concurrent holdout evaluations."""
    run = Path(run)
    output = run / "holdout"
    with (run / "config.yml").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        cfg = Config(run / "config.yml")
        train = basin_ids(cfg.train_basin_file)
        test = basin_ids(cfg.test_basin_file)
        if set(train) & set(test) or set(train) != set(
            basin_ids(cfg.validation_basin_file)
        ):
            raise ValueError(
                "Validation must use fitting basins only and holdouts must be disjoint"
            )
        cfg.validate(training=False, period="test")
        if (
            (len(train), len(test), cfg.epochs) != (49, 27, 30)
            or cfg.target_variables != [TARGET]
            or cfg.dataset != "hourly_camels_us"
            or cfg.test_start_date + pd.Timedelta(hours=cfg.sequence_length) != START
            or cfg.test_end_date + pd.Timedelta(days=1) != STOP
        ):
            raise ValueError("Unexpected OWP snow experiment configuration")

        epoch, medians = select_epoch(run, train)
        path = run / f"model_epoch{epoch:03d}.pt"
        state = torch.load(
            path.with_suffix(".state.pt"), map_location="cpu", weights_only=True
        )
        digest = _weight_digest(path)
        if (
            state["epoch"] != epoch
            or state["weight_sha256"] != digest
            or state["train_basins"] != train
        ):
            raise ValueError(
                "Checkpoint does not match the selected epoch and training basins"
            )
        model = NgenLSTM.from_config(cfg)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        dataset = HourlyCamelsDataset(cfg, period="test", run_dir=run)
        _, raw = evaluate(model.to(cfg.device), dataset, device=cfg.device)
        # Both periods share a single continuous replay. Retain signed native mm/h.
        pred = raw[["basin", "date", "target", "observed", "predicted"]]
        clock = pd.date_range(START, STOP, freq="h", inclusive="left")
        if set(pred.basin) != set(test) or not pred.target.eq(TARGET).all():
            raise ValueError("Unexpected test basin or target")
        rows = []
        for basin, part in pred.groupby("basin"):
            if not pd.DatetimeIndex(part.date).equals(clock):
                raise ValueError(f"Incomplete hourly prediction grid for {basin}")
            for period, start in (("full", START), ("WY2013", WY2013)):
                rows.append(
                    {
                        "basin": basin,
                        "period": period,
                        **metrics(part[part.date >= start]),
                    }
                )
        scores = pd.DataFrame(rows)
        # Count every holdout, but aggregate only defined, complete scores.
        summary_input = scores.copy()
        summary_input.loc[scores.status != "ok", ["nse", "volume_bias_pct"]] = np.nan
        summary = summary_input.groupby("period", sort=False).agg(
            basins=("basin", "size"),
            scored=("status", lambda s: s.eq("ok").sum()),
            passed=("passed", "sum"),
            median_nse=("nse", "median"),
            median_bias_pct=("volume_bias_pct", "median"),
            median_abs_bias_pct=("volume_bias_pct", lambda s: s.abs().median()),
        )
        selection = {
            "epoch": epoch,
            "weight_sha256": digest,
            "criterion": "Highest median validation NSE, earliest tie",
            "median_validation_nse": medians[epoch - 1],
            "validation_medians_by_epoch": medians,
            "train": train,
            "holdout": test,
            "minimum_nse": MIN_NSE,
            "maximum_absolute_volume_bias_pct": MAX_BIAS,
        }
        with TemporaryDirectory(dir=run) as folder:
            stage = Path(folder)
            (stage / "selection.json").write_text(
                json.dumps(selection, indent=2, allow_nan=False) + "\n"
            )
            scores.to_csv(stage / "metrics.csv", index=False)
            summary.to_csv(stage / "summary.csv")
            pred.to_csv(stage / "predictions.csv", index=False)
            stage.rename(output)
        print(
            f"Selected epoch {epoch} with median validation NSE {medians[epoch - 1]:.5f}"
        )
        print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    score(parser.parse_args().run)
