"""Checkpoint evaluation for daily and hourly runs."""

import argparse
from pathlib import Path

import torch

from neuralngen.dataset import dataset_class
from neuralngen.models import NgenLSTM
from neuralngen.utils import Config

from .epoch_validation import evaluate, report


def validate(
    cfg_path, model_path, device="cpu", period="validation", mode=None, output=None
):
    path = Path(model_path)
    cfg = Config(cfg_path or path.parent / "config.yml")
    cfg.validate(training=False, period=period)
    dataset = dataset_class(cfg)(cfg, period=period, run_dir=path.parent)
    model = NgenLSTM.from_config(cfg)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    metrics, pred = evaluate(model.to(device), dataset, device, mode)
    report(metrics)
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(folder / "metrics.csv", index=False)
        pred.to_csv(folder / "predictions.csv", index=False)
    return metrics, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="cfg_path")
    parser.add_argument("--model", dest="model_path", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--period", choices=["validation", "test"], default="validation"
    )
    parser.add_argument("--mode", choices=["spatial", "temporal"])
    parser.add_argument("--output", help="Directory for metrics and time series CSVs")
    validate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
