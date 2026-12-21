"""Offline end-to-end verification using synthetic weather, runoff and observations.

Use a selected real upstream closure with the NGIAB v2.2 attribute mapping or
the built-in fixture. Do not compare this experiment to measured gauge NSE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.attributes import NGIAB_V22, load_attributes
from neuralngen.distributed.data import load_study
from neuralngen.distributed.example import synthetic_runoff, weather
from neuralngen.distributed.fabric import load_network, write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import SaintVenant
from neuralngen.distributed.training import (
    CHUNK_HOURS,
    DistributedLSTM,
    evaluate,
    gauge_metrics,
    train,
)
from neuralngen.utils.performance_measures import nse


def make_case(directory, fabric, outlet, train_days, *, weather_offset_hours=0):
    """Use another segment of the seeded storm generator for a second basin."""
    if train_days < 1 or weather_offset_hours < 0:
        raise ValueError(
            "Use positive train_days and a nonnegative weather_offset_hours"
        )
    directory.mkdir(parents=True, exist_ok=False)
    path = fabric or write_example_gpkg(directory / "demo.gpkg")
    net = load_network(path, outlet=outlet)
    attrs = load_attributes(path, net.divide_ids, NGIAB_V22 if fabric else None)
    attrs.to_csv(directory / "static.csv")
    start = 24 * 14
    valid = start + 24 * train_days
    test = valid + 24 * max(7, train_days // 4)
    hours = test + 24 * max(7, train_days // 4)
    dates = pd.date_range("2000-01-01", periods=hours, freq="h")
    x = weather(len(net), hours + weather_offset_hours)[:, weather_offset_hours:]
    frames = [
        pd.DataFrame(
            {
                "time": dates,
                "divide_id": name,
                "APCP_surface": site[:, 0],
                "TMP_2maboveground": site[:, 1],
            }
        )
        for name, site in zip(net.divide_ids, x)
    ]
    pd.concat(frames).to_csv(directory / "forcing.csv", index=False)
    depth = synthetic_runoff(x)
    src = torch.from_numpy(depth * np.asarray(net.area_km2)[:, None] / 3.6)
    terminal = [i for i, j in enumerate(net.downstream) if j == -1]
    locations = {net.reach_ids[i]: [i] for i in sorted({0, len(net) // 2})}
    if outlet in net.nexus_ids:
        if len(terminal) == 1:
            locations.pop(net.reach_ids[terminal[0]], None)
        locations[outlet] = terminal
    else:
        for i in terminal:
            locations[net.reach_ids[i]] = [i]
    # Generate references on a substantially finer grid than the student.
    solver = SaintVenant(net, cell_length_m=125)
    t = time.monotonic()
    q = []
    state = None
    for i, block in enumerate(src.split(168, dim=1)):
        out = solver(block, state)
        state = out.state
        q.append(
            torch.stack(
                [out.discharge[faces].sum(0) for faces in locations.values()]
            ).numpy()
        )
        if i % 26 == 0:
            print(f"Teacher week {i + 1} | {time.monotonic() - t:.1f} s", flush=True)
    raw = np.concatenate(q, axis=1)
    frames = []
    for i, name in enumerate(locations):
        values = raw[i].copy()
        values[(np.arange(hours) + i * 11) % 83 == 0] = np.nan
        frames.append(
            pd.DataFrame(
                {
                    "time": dates,
                    "location_id": name,
                    "signed_discharge_m3s": values,
                }
            )
        )
    pd.concat(frames).dropna().to_csv(directory / "observations.csv", index=False)
    manifest = directory / "case.json"
    manifest.write_text(
        json.dumps(
            {
                "fabric": str(path.resolve()),
                "outlet": outlet,
                "attributes": "static.csv",
                "forcings": "forcing.csv",
                "observations": "observations.csv",
                "train_start": str(dates[start]),
                "validation_start": str(dates[valid]),
                "test_start": str(dates[test]),
            },
            indent=2,
        )
    )
    return manifest


@torch.no_grad()
def reference_routing(dataset):
    """Isolate grid effects by routing the generator's actual local runoff.

    This diagnostic is meaningful only for these manufactured cases. It never
    contributes gradients, scalers, model selection or LSTM initialization.
    """
    domain = dataset.domain
    net = domain.network
    channel = SaintVenant(net)
    depth = synthetic_runoff(domain.forcing.numpy())
    lateral = torch.from_numpy(depth * np.asarray(net.area_km2)[:, None] / 3.6)
    state = None
    gauges = []
    worst = 0.0
    for block in lateral.split(CHUNK_HOURS, dim=1):
        result = channel(block, state)
        state = result.state
        gauges.append(dataset.gauge_discharge(result.discharge))
        worst = max(worst, result.residual.abs().max().item())
    predicted = torch.cat(gauges, dim=1)[:, dataset.test].numpy()
    rows = []
    for i, gauge in enumerate(dataset.gauges):
        obs = dataset.observed[i, dataset.test].numpy()
        pred = predicted[i]
        valid = np.isfinite(obs)
        frame = pd.DataFrame(
            {
                "time": domain.times[dataset.test],
                "location_id": gauge.location_id,
                "observed_m3s": obs,
                "predicted_m3s": pred,
            }
        )
        row = gauge_metrics(frame).iloc[0].to_dict()
        row.update(
            divides=len(net),
            max_hourly_residual_m3=worst,
            reversed_reference=int((obs < 0).sum()),
            reversed_coarse=int((valid & (pred < 0)).sum()),
            both_reversed=int(((obs < 0) & (pred < 0)).sum()),
            min_observed_m3s=obs[valid].min() if valid.any() else np.nan,
            min_predicted_m3s=pred[valid].min() if valid.any() else np.nan,
        )
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def local_skill(model, dataset):
    """Score the withheld incremental signal, available only in this experiment.

    The gauge objective never sees these local labels. A very good outlet fit
    can conceal compensating errors in contributions from different branches.
    """
    domain = dataset.domain
    reference = synthetic_runoff(domain.forcing.numpy())[:, dataset.test]
    state = None
    blocks = []
    model.eval()
    for forcing in domain.forcing.split(CHUNK_HOURS, dim=1):
        x, state = model(forcing, domain.attributes, state)
        blocks.append(x)
    prediction = torch.cat(blocks, dim=1).numpy()[:, dataset.test]
    rows = []
    for name, y, p in zip(domain.network.divide_ids, reference, prediction):
        rows.append(
            {
                "divide_id": name,
                "test_hours": len(y),
                "nse": nse(y, p),
                "observed_mm": y.sum(),
                "predicted_mm": p.sum(dtype=np.float64),
                "bias_pct": 100 * (p.sum(dtype=np.float64) / y.sum() - 1)
                if y.sum() > 0
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fabric", type=Path)
    parser.add_argument("--outlet")
    parser.add_argument("--days", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = load_study(make_case(args.directory, args.fabric, args.outlet, args.days))
    best = train(dataset, args.directory / "training", epochs=args.epochs)
    system = DistributedLSTM(OWPLSTM.from_owp(best), dataset.domain)
    scores, pred, divides = evaluate(system, dataset, "test")
    divides.to_csv(args.directory / "test_divides.csv", index=False)
    local = local_skill(system.local, dataset)
    local.to_csv(args.directory / "local_skill.csv", index=False)
    print(scores.to_string(index=False), flush=True)
    print(f"Median incremental test NSE {local.nse.median():.4f}", flush=True)
    scores.to_csv(args.directory / "test_metrics.csv", index=False)
    pred.to_csv(args.directory / "test_predictions.csv", index=False)
    routing = reference_routing(dataset)
    routing.to_csv(args.directory / "reference_runoff.csv", index=False)
    print(f"Median test NSE with known runoff {routing.nse.median():.4f}", flush=True)
