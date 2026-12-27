"""Controlled test with known incremental runoff and a nonlinear outlet gauge."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from panels import HERE, OUT, Arrays, panel
from replay import log, save

from neuralngen.distributed.routing import SaintVenant, route_cuda_group
from neuralngen.distributed.training import _chunks


def rainfall_runoff(weather, terrain):
    """Four storage balances with hourly amounts in mm and no hidden weather."""
    z, s = terrain.T
    steep = s / (s + 85.0)
    high = z / (z + 700.0)
    n = len(z)
    rain = weather[:, :, 0]
    temp = weather[:, :, 1] - 273.15
    capacity = 175.0 - 80.0 * steep + 25.0 * high
    tau_quick = 2 + 15 * (1.0 - steep)
    tau_slow = 24 * (15 + 60 * high)
    fast = 1.0 - np.exp(-1 / tau_quick)
    slow = 1.0 - np.exp(-1 / tau_slow)
    snow = np.zeros(n)
    soil = 0.4 * capacity
    rapid = np.zeros(n)
    base = np.zeros(n)
    initial = soil.copy()
    q = np.empty_like(rain)
    et = np.empty_like(rain)
    residual = 0.0
    for j in range(rain.shape[1]):
        p, c = rain[:, j], temp[:, j]
        ice = p * np.clip((2.0 - c) / 3.0, 0.0, 1.0)
        snow += ice
        melt = np.minimum(snow, (0.09 + 0.07 * high) * np.maximum(c, 0.0))
        snow -= melt
        water = p - ice + melt
        # Steep, wet catchments give more rapid response. Outflow also
        # contains slower soil drainage, entirely upstream of the channel.
        bypass = water * (0.03 + 0.20 * steep + 0.45 * (soil / capacity) ** 3)
        soil += water - bypass
        excess = np.maximum(soil - capacity, 0.0)
        soil -= excess
        et[:, j] = np.minimum(soil, 0.008 * np.maximum(0.0, c + 3.0) * soil / capacity)
        soil -= et[:, j]
        recharge = soil * (0.0004 + 0.0012 * (soil / capacity) ** 2)
        soil -= recharge
        base += recharge
        rapid += bypass + excess
        q[:, j] = fast * rapid + slow * base
        rapid *= 1.0 - fast
        base *= 1.0 - slow
    imbalance = (
        initial + rain.sum(1) - et.sum(1) - q.sum(1) - snow - soil - base - rapid
    )
    residual = float(np.max(abs(imbalance)))
    assert residual < 1.0e-8 and np.min(q) >= 0
    return q, et, residual


@dataclass(frozen=True)
class Scenario:
    spatial: bool = False

    def cases(self):
        (studies, taps), _ = panel("pilot", "year")
        if self.spatial:
            from spatial_rain import spatial_study

            studies = tuple(spatial_study(s, contrast=0.8) for s in studies)
        return studies, taps

    def arrays(self, studies, taps, device):
        if self.spatial:
            from spatial_rain import SpatialArrays

            return SpatialArrays(studies, taps, device)
        return Arrays(studies, taps, device)

    @property
    def cache(self):
        return OUT / ("synthetic_spatial" if self.spatial else "synthetic")

    def table(self, name):
        return HERE / (name + ("_spatial" if self.spatial else "") + ".csv")


def build(scenario):
    studies, _ = scenario.cases()
    weather = np.concatenate(
        [s.domain.forcing[:, : s.validation.stop].numpy() for s in studies]
    )
    attrs = np.concatenate([s.domain.attributes.numpy() for s in studies])
    q, et, balance = rainfall_runoff(weather, attrs)
    rows = []
    for s in studies:
        g = s.camels_source["gauge_id"]
        net = s.domain.network
        idx = slice(len(rows), len(rows) + len(net))
        x = q[idx]
        save(
            scenario.cache / f"{g}_teacher.npz",
            gauge=g,
            q=x,
            divide=np.array(net.divide_ids),
        )
        rows.extend(
            {
                "gauge": g,
                "divide": div,
                "area": a,
                "rain_mm": p,
                "runoff_mm": y,
                "evaporation_mm": e,
            }
            for div, a, p, y, e in zip(
                net.divide_ids,
                net.area_km2,
                weather[idx, :, 0].sum(1),
                x.sum(1),
                et[idx].sum(1),
            )
        )
    pd.DataFrame(rows).to_csv(scenario.table("truth"), index=False, float_format="%.9g")
    log("teacher", len(rows), q.shape[-1], "hours", balance, "mm max closure error")


@torch.no_grad()
def route(scenario):
    studies, _ = scenario.cases()
    channels = []
    lateral = []
    hours = studies[0].validation.stop
    for s in studies:
        g = s.camels_source["gauge_id"]
        net = s.domain.network
        with np.load(scenario.cache / f"{g}_teacher.npz") as data:
            np.testing.assert_array_equal(data["divide"], net.divide_ids)
            x = torch.from_numpy(data["q"])
        c = SaintVenant(net)
        c.prepare_cuda(torch.device("cuda:0"))
        channels.append(c)
        lateral.append(
            x * (torch.tensor(net.area_km2, dtype=torch.double)[:, None] / 3.6)
        )
    y = np.empty((len(studies), hours))
    states = [None] * len(studies)
    for cut in _chunks(0, hours):
        results = route_cuda_group(channels, [x[:, cut] for x in lateral], states)
        for i, (s, r) in enumerate(zip(studies, results)):
            states[i] = r.state
            y[i, cut] = s.gauge_discharge(r.discharge)[0].numpy()
    for s, row in zip(studies, y):
        g = s.camels_source["gauge_id"]
        save(
            scenario.cache / f"{g}_outlet.npz",
            gauge=g,
            q=row,
            utc=s.domain.times[:hours].to_numpy().astype("datetime64[ns]"),
        )
    log("teacher outlet", len(y), hours)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("local", "route"))
    p.add_argument("--spatial", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "local":
        build(Scenario(args.spatial))
    else:
        route(Scenario(args.spatial))


if __name__ == "__main__":
    main()
