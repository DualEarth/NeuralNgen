"""Generate an uncalibrated three-reach fixture with synthetic gauge records."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .fabric import load_network, write_example_gpkg
from .routing import SaintVenant


def weather(sites, hours):
    """Seeded moving storms. No field data or fitted parameters."""
    rng = np.random.default_rng(81)
    t = np.arange(hours)
    storm = rng.gamma(1.2, 2, hours) * (rng.random(hours) < 0.15)
    storm[::36] += 2
    rain = np.convolve(storm, [0.25, 0.5, 0.25], "full")[:hours]
    temperature = (
        283 + 6 * np.cos(2 * np.pi * (t - 14) / 24) + 4 * np.sin(2 * np.pi * t / 8760)
    )
    forcing = []
    for j in range(sites):
        local = np.pad(rain, (j % 3, 0))[:hours] * (0.8 + 0.1 * (j % 5))
        forcing.append(np.column_stack([local, temperature - j % 6]))
    return np.stack(forcing)


def synthetic_runoff(forcing):
    """Separate conceptual reservoir used only as a synthetic teacher."""
    runoff = np.zeros(forcing.shape[:2])
    for j, (site, out) in enumerate(zip(forcing, runoff)):
        release = 1 / (6 + j % 7)
        storage = 0.4
        for t, (rain, temperature) in enumerate(site):
            storage += rain * (0.22 + 0.06 * (j % 4))
            out[t] = storage * release
            storage -= out[t]
    return runoff


def _write_geojson(root, network):
    """Schematic fixture for ngen. Areas come from the synthetic table."""
    divides = []
    for i, (name, area, nx) in enumerate(
        zip(network.divide_ids, network.area_km2, network.nexus_ids)
    ):
        ring = [[i, 0], [i + 1, 0], [i, 1], [i, 0]]
        divides.append(
            {
                "type": "Feature",
                "id": name,
                "properties": {"areasqkm": area, "toid": nx},
                "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]},
            }
        )
    nexuses = [
        {
            "type": "Feature",
            "id": name,
            "properties": {"toid": target},
            "geometry": {"type": "Point", "coordinates": [i + 1, 0]},
        }
        for i, (name, target) in enumerate([("nex-3", "cat-3"), ("tnx-0", "cat-0")])
    ]
    for name, features in [("divides", divides), ("nexus", nexuses)]:
        (root / f"{name}.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features}) + "\n"
        )


def write_example(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    net = load_network(write_example_gpkg(root / "fabric.gpkg"))
    _write_geojson(root, net)
    # Four complete training windows and two separate weekly holdouts.
    train_start, validation_start, test_start = 4 * 24, 32 * 24, 39 * 24
    dates = pd.date_range("2000-01-01", periods=46 * 24, freq="h")
    x = weather(len(net), len(dates))
    records = [
        pd.DataFrame(
            {
                "time": dates,
                "divide_id": key,
                "APCP_surface": site[:, 0],
                "TMP_2maboveground": site[:, 1],
            }
        )
        for key, site in zip(net.divide_ids, x)
    ]
    pd.concat(records).to_csv(root / "forcing.csv", index=False)
    depth = synthetic_runoff(x)
    lateral = depth * np.array(net.area_km2)[:, None] / 3.6
    y = SaintVenant(net, cell_length_m=250)(torch.from_numpy(lateral)).discharge.numpy()
    gauges = [
        pd.DataFrame(
            {"time": dates, "location_id": net.reach_ids[i], "discharge_m3s": y[i]}
        )
        for i in (0, 2)
    ]
    pd.concat(gauges).to_csv(root / "observations.csv", index=False)
    path = root / "case.json"
    path.write_text(
        json.dumps(
            {
                "fabric": "fabric.gpkg",
                "forcings": "forcing.csv",
                "observations": "observations.csv",
                "train_start": str(dates[train_start]),
                "validation_start": str(dates[validation_start]),
                "test_start": str(dates[test_start]),
            },
            indent=2,
        )
        + "\n"
    )
    return path
