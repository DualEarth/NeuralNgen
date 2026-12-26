"""Compare two training epochs from the same regional checkpoint.

This controlled comparison changes only the training residual denominators for
epochs 23 and 24. It emits no deployable model. The source run provides the
control. Validation retains its original denominators on both branches.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.data import load_study
from neuralngen.distributed.training import _recurrent_precision, _Region, train_epoch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RUN = RUNS / "coast_30_round_02"
CHECK = RUNS / "coastal_scale_check"
DATA = Path("/data/ngen")


def branch():
    torch.set_num_threads(1)
    first = json.loads((RUNS / "coast_30_pair/decision.json").read_text())
    cases = first["training"] + [first["gauge"]] + first["rule"]["additional"]
    files = [
        (DATA / "coastal" if key.isdecimal() else DATA) / key / "inputs/case.json"
        for key in cases
    ]
    region = _Region([load_study(path) for path in files], "cuda")
    initial = torch.load(CHECK / "initial.pt", weights_only=True, map_location="cpu")
    if (
        initial["epoch"] != 22
        or initial["fingerprint"] != region.input_signature
        or initial["device"] != str(region.device)
        or initial["routing_device"] != str(region.device)
        or initial["cudnn_rnn_precision"] != "ieee"
    ):
        raise ValueError("Expected the 12-network CUDA fit through epoch 22")
    model = region.local
    optimizer = torch.optim.Adam(model.parameters())
    model.load_state_dict(initial["model"])
    optimizer.load_state_dict(initial["optimizer"])
    torch.cuda.set_rng_state(initial["cuda_rng"], region.device)
    torch.set_rng_state(initial["rng"])
    region.prepare_routing(initial["routing_device"])
    # This archived unswitched v8 fit used the pooled depth deviation
    # to set the gauge offsets. Keep its published objective reproducible.
    pooled_std = region.local.output_std.cpu()
    region.scales = tuple(s.gauge_scales(pooled_std) for s in region.studies)
    original = region.scales
    pooled = region.pooled_scales()
    coefficients = torch.cat([a / b for a, b in zip(pooled, original)]).square()
    print(
        "Two largest relative coefficients", (coefficients / coefficients.sum()).topk(2)
    )
    for epoch in (23, 24):
        with _recurrent_precision(initial):
            stats = train_epoch(region, optimizer, pooled_depth=True)
        evaluation = region.validation()
        metrics = evaluation.metrics.copy()
        metrics.insert(0, "epoch", epoch)
        metrics.to_csv(CHECK / f"pooled-{epoch}.csv", index=False)
        print(json.dumps({"epoch": epoch, **stats}), flush=True)


def compare():
    records = pd.read_csv(RUN / "validation_history.csv")
    paired = []
    for epoch in (23, 24):
        if epoch not in records.epoch.values:
            print(f"Waiting for control epoch {epoch}")
            return
        control = records[records.epoch == epoch].sort_values("location_id")
        pooled = pd.read_csv(CHECK / f"pooled-{epoch}.csv").sort_values("location_id")
        fields = ["epoch", "location_id", "hours", "valid", "status"]
        pd.testing.assert_frame_equal(
            control[fields].reset_index(drop=True),
            pooled[fields].reset_index(drop=True),
        )
        for name, frame in (("control", control), ("pooled", pooled)):
            if (
                len(frame) != 13
                or not frame.status.eq("ok").all()
                or not np.isfinite(frame[["normalized_mse", "nse", "volume_bias_pct"]])
                .all()
                .all()
            ):
                raise ValueError("Incomplete validation")
            paired.append(
                {
                    "epoch": epoch,
                    "training_scale": name,
                    "validation_loss": frame.normalized_mse.mean(),
                    "median_nse": frame.nse.median(),
                    "median_abs_bias_pct": frame.volume_bias_pct.abs().median(),
                }
            )
    summary = pd.DataFrame(paired)
    summary.to_csv(CHECK / "comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    if not (CHECK / "pooled-24.csv").is_file():
        branch()
    compare()
