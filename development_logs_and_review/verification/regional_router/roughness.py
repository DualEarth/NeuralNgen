"""Repeat paired source-hour perturbations under alternative fixed Manning values."""

import argparse
import csv
import time

import numpy as np
import torch
from directions import residuals
from events import GAUGES, HERE, OUT, forcing, scaled_roughness, sources
from response import paired


@torch.no_grad()
def run(g, net, level, pct):
    path = OUT / f"roughness_{g}_{level}_{pct}.npz"
    if not path.is_file():
        x, index, _, _ = forcing(g, net, level)
        solved = paired(scaled_roughness(net, pct / 100), x, 10)
        midpoint = (solved["plus_m3s"] + solved["minus_m3s"]) * 0.5
        np.savez(
            path,
            taps=solved["taps"],
            midpoint=midpoint,
            index=index,
            retained=solved["retained"],
        )
        print(time.strftime("%H:%M:%S", time.gmtime()), g, level, pct, flush=True)
    return path


def summarize(g, level, pct):
    baseline = residuals(g, level, 10)
    with np.load(OUT / f"roughness_{g}_{level}_{pct}.npz") as d:
        assert baseline["index"] == int(d["index"])
        reference = np.where(baseline["valid"], baseline["residual"], 0)
        residual = np.where(baseline["valid"], d["midpoint"] - baseline["observed"], 0)
        direction = float(reference @ baseline["hydraulic"])
        new = float(residual @ d["taps"])
        held = float(reference @ d["taps"])
        return {
            "gauge": g,
            "level": level,
            "manning_factor": pct / 100,
            "valid": int(baseline["valid"].sum()),
            "original_direction": direction,
            "same_residual_direction": held,
            "new_direction": new,
            "changed_sign": int(direction * new < 0),
            "same_residual_changed_sign": int(direction * held < 0),
            "reference_lag_h": float(
                np.arange(120) @ baseline["hydraulic"] / baseline["hydraulic"].sum()
            ),
            "new_lag_h": float(np.arange(120) @ d["taps"] / d["taps"].sum()),
            "response_l1": float(np.abs(d["taps"] - baseline["hydraulic"]).sum()),
            "retained_120": float(d["retained"]),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    i, n = args.part
    nets = sources()
    rows = []
    for g in GAUGES[i::n]:
        for level in ("peak", "typical"):
            for pct in (75, 125):
                if args.collect:
                    rows.append(summarize(g, level, pct))
                else:
                    run(g, nets[g], level, pct)
    if args.collect:
        with (HERE / "roughness.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
