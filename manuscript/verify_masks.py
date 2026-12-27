"""Audit the distributed loss with one scaled residual at a time on the two real masks."""

import argparse
import csv
from pathlib import Path

import torch

from neuralngen.distributed.data import load_study
from neuralngen.distributed.training import (
    _loss_contribution,
    _Region,
    _training_windows,
)


def check(data):
    region = _Region(
        [
            load_study(data / name / "inputs/case.json")
            for name in ("carmel", "arroyo_seco")
        ]
    )
    windows = _training_windows(region.first.train)
    hours = torch.cat([torch.arange(w.start, w.stop) for w in windows])
    reference = torch.arange(region.first.train.start, region.first.train.stop)
    assert torch.equal(hours, reference)
    rows = []
    for s, scales, counts in zip(region.studies, region.scales, region.counts):
        for idx, gauge in enumerate(s.gauges):
            total = 0.0
            active = 0
            for w in windows:
                y = s.observed[:, w]
                p = y.nan_to_num().clone()
                p[idx] += scales[idx]
                active += int(torch.isfinite(y[idx]).any())
                objective = _loss_contribution(p, y, scales[:, None], counts)
                total += objective.item() * len(windows) * len(s.gauges) / region.gauges
            loss = total / len(windows)
            assert abs(loss - 1 / region.gauges) < 1e-12
            rows.append(
                {
                    "gauge": gauge.location_id,
                    "training_hours": int(counts[idx].item()),
                    "scale_m3s": scales[idx].item(),
                    "windows": len(windows),
                    "observed_windows": active,
                    "unit_residual_loss": loss,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = check(args.data)
    with (Path(__file__).resolve().parent / "data/masks.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
