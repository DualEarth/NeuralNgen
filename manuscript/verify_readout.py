"""Compare measured gauge depths with the local bound of the third frozen export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent


def main():
    run = HERE.parent / "runs/coast_30_round_03"
    best = json.loads((run / "best.json").read_text())
    study = json.loads((run / "study.json").read_text())
    config = run / best["config"]
    model = OWPLSTM.from_owp(config)
    if model.fit_signature != study["fingerprint"] or model.training:
        raise ValueError("Expected the selected regional model in inference mode")
    head = model.network.head
    norm = head.weight.detach().double().abs().sum().item()
    offset = head.bias.item()
    bound = max(0, model.output_mean.item() + model.output_std.item() * (norm + offset))
    series = pd.read_csv(config.parent / "validation_predictions.csv")
    records = []
    for basin in study["basins"]:
        for gauge in basin["gauges"]:
            key = gauge["location_id"]
            values = series[series.location_id == key].observed_m3s.dropna()
            d = 3.6 * values / gauge["area_km2"]
            high = d > bound
            if not np.isfinite(d).all() or d.sum() <= 0:
                raise ValueError(f"Invalid depth record at {key}")
            records.append(
                {
                    "location_id": key,
                    "readout_bound_mm_h": bound,
                    "valid": len(d),
                    "peak_depth_mm_h": d.max(),
                    "hours_above_bound": high.sum(),
                    "volume_share_pct": 100 * d[high].sum() / d.sum(),
                    "excess_share_pct": 100 * (d[high] - bound).sum() / d.sum(),
                }
            )
    frame = pd.DataFrame(records)
    frame.to_csv(HERE / "data/readout.csv", index=False)
    print(
        "Bound, valid, above, median shares",
        bound,
        frame.valid.sum(),
        frame.hours_above_bound.sum(),
        frame.volume_share_pct.median(),
        frame.excess_share_pct.median(),
    )


if __name__ == "__main__":
    main()
