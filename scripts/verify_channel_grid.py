"""Manufactured runoff over a fixed network to check spatial/time refinement.

This offline numerical study uses no measured flow or meteorological data.
Save one CSV and a metadata file per grid for inspection and comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.fabric import load_network, write_example_gpkg
from neuralngen.distributed.routing import SaintVenant


def hydrograph(hours, areas):
    """Piecewise-constant storm runoff with recession, dry spells and phased tributaries."""
    t = np.arange(hours, dtype=float)
    values = []
    for site, area in enumerate(areas):
        phase = (t - 2 * (site % 4)) % 336
        peak = (0.3 + 0.25 * (site % 5)) * (1 + 0.7 * np.cos(2 * np.pi * t / 8760))
        depth = np.where(
            phase < 240, 0.018 + peak * (phase / 6) ** 2 * np.exp(2 - phase / 3), 0.0
        )
        depth += np.where((phase >= 98) & (phase < 102), 1.5 * peak, 0.0)
        values.append(depth * area / 3.6)
    return torch.tensor(np.stack(values), dtype=torch.float64)


@torch.no_grad()
def study(network, folder, hours, lengths):
    source = hydrograph(hours, network.area_km2)
    reference = None
    for spacing in lengths:
        start = time.perf_counter()
        solver = SaintVenant(network, cell_length_m=spacing)
        state = solver.initial_state()
        series = []
        steps = 0
        max_error = 0.0
        for offset, chunk in enumerate(source.split(168, dim=1)):
            result = solver(chunk, state)
            state = result.state
            steps += result.steps
            max_error = max(max_error, result.residual.abs().max().item())
            series.append(result.discharge.numpy())
            if offset % 4 == 0:
                print(
                    f"{spacing:g} m | week {offset + 1} | {steps} substeps | {time.perf_counter() - start:.1f} s",
                    flush=True,
                )
        q = np.concatenate(series, axis=1)
        pd.DataFrame(q.T, columns=network.reach_ids).to_csv(
            folder / f"q_{spacing:g}m.csv", index_label="hour"
        )
        outlet = q[np.array(network.downstream) == -1].sum(axis=0)
        ledger = (float(source.sum()) - outlet.sum()) * 3600 - float(
            solver.storage(state)
        )
        diagnostics = {
            "grid_m": spacing,
            "cells": len(solver.dx),
            "hours": hours,
            "steps": steps,
            "seconds": time.perf_counter() - start,
            "max_abs_hourly_error_m3": max_error,
            "total_error_m3": ledger,
            "peak_m3s": outlet.max(),
            "min_m3s": outlet.min(),
            "volume_m3": outlet.sum() * 3600,
            "final_storage_m3": float(solver.storage(state)),
        }
        if reference is not None:
            diagnostics["relative_l1_previous_grid"] = (
                np.abs(reference - outlet).sum() / outlet.sum()
            )
            diagnostics["relative_peak_change"] = outlet.max() / reference.max() - 1
        reference = outlet
        print(json.dumps(diagnostics), flush=True)
        (folder / f"diagnostics_{spacing:g}m.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n"
        )
        if (
            max_error > 1e-5
            or abs(ledger) > 1e-7 * float(source.sum()) * 3600
            or outlet.min() < 0
        ):
            raise RuntimeError("Failed channel mass/positivity check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fabric", type=Path)
    parser.add_argument("--outlet")
    parser.add_argument("--hours", type=int, default=336)
    parser.add_argument(
        "--spacing", type=float, nargs="+", default=[1000, 500, 250, 125]
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    path = args.fabric or write_example_gpkg(args.directory / "example.gpkg")
    network = load_network(path, outlet=args.outlet)
    study(network, args.directory, args.hours, args.spacing)
