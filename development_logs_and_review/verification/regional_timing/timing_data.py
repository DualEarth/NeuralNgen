"""Load and verify the eight source networks and their controlled pilot inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import fftconvolve
from teacher import rainfall_runoff

from neuralngen.distributed.fabric import CompoundSection, Network
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.travel import TravelProjection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "runs/regional_v11"
EXPERIMENT = WORK / "trials"
META = ROOT / "runs/owp_snow_distributed_v10/study.json"
SOURCES = (
    "03455500",
    "02465493",
    "08050800",
    "02395120",
    "09508300",
    "01170100",
    "11451100",
    "08082700",
)
RATES = (0.01, 0.1, 1.0)
WARM = 31 * 24
END = WARM + 52 * 168
LENGTH = END + 26 * 168
CUTS = {"fit": slice(WARM, END), "future": slice(END, LENGTH)}
REAL_START = pd.Timestamp("2000-10-01")
REAL_FIT = pd.Timestamp("2001-10-01")
REAL_END = pd.Timestamp("2011-10-01")
REAL_CUT = slice((REAL_FIT - REAL_START).days * 24, (REAL_END - REAL_START).days * 24)


def checksum(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def folder(kind):
    return (
        EXPERIMENT / {"replicated": "synthetic", "spatial": "synthetic_spatial"}[kind]
    )


@dataclass
class Source:
    gauge: str
    network: Network
    weights: np.ndarray
    attributes: np.ndarray
    weather: np.ndarray
    utc: np.ndarray
    taps: np.ndarray
    outlet: np.ndarray
    truth: np.ndarray | None

    @property
    def factor(self):
        return sum(self.network.area_km2) / 3.6

    def direct(self, x):
        return self.weights @ x.astype(float)

    def geometry(self):
        """Expected channel path from uniformly distributed lateral inflow."""
        length = np.asarray(self.network.length_m) / 1000.0
        down = self.network.downstream
        cumulative = length.copy()
        count = np.ones(len(length), dtype=int)
        for i in range(len(length) - 1, -1, -1):
            if down[i] >= 0:
                assert down[i] > i
                cumulative[i] += cumulative[down[i]]
                count[i] += count[down[i]]
        return pd.DataFrame(
            {
                "gauge": self.gauge,
                "divide": self.network.divide_ids,
                "weight": self.weights,
                "area_km2": self.network.area_km2,
                "elevation": self.attributes[:, 0],
                "slope": self.attributes[:, 1],
                "path_km": cumulative - 0.5 * length,
                "reaches": count,
                **{
                    f"centroid_{r:g}": self.taps[i] @ np.arange(self.taps.shape[2])
                    for i, r in enumerate(RATES)
                },
            }
        )


def networks():
    cases = json.loads(META.read_text())["basins"]
    rows = {e["camels_hourly"]["gauge_id"]: e for e in cases}
    assert len(rows) == 41 and set(SOURCES) <= rows.keys()
    for g in SOURCES:
        record = rows[g]
        n = record["network"]
        net = Network(**dict(n, section=CompoundSection(**n["section"])))
        (gauge,) = record["gauges"]
        assert (
            sorted(gauge["faces"])
            == np.flatnonzero(np.array(net.downstream) == -1).tolist()
        )
        np.testing.assert_allclose(gauge["area_km2"], sum(net.area_km2), rtol=1e-10)
        yield g, net, record["case_signature"]


def reference_taps(g, net):
    groups = []
    for rate in RATES:
        with np.load(WORK / f"tangents/{rate:g}/{g}.npz") as data:
            assert data["gauge"].item() == g and data["rate"].item() == rate
            np.testing.assert_array_equal(data["divide"], net.divide_ids)
            np.testing.assert_allclose(data["area"], net.area_km2)
            grad = data["grad"]
            assert np.isfinite(grad).all() and grad.shape == (len(net), 336)
            assert np.max(abs(grad.sum(1) - 1)) < 0.01
            grad = grad.clip(0)
            groups.append(grad / grad.sum(1, keepdims=True))
    return np.stack(groups)


def read(kind):
    cases = []
    for g, net, signature in networks():
        with np.load(WORK / f"e3/{g}_local.npz") as f:
            assert f["gauge"].item() == g and f["signature"].item() == signature
            np.testing.assert_array_equal(f["divide"], net.divide_ids)
            w = f["weights"]
            a = f["attributes"]
            np.testing.assert_allclose(
                w, np.array(net.area_km2) / sum(net.area_km2), rtol=1e-9
            )
            time = f["time"][:LENGTH]
            weather = f["weather"][:LENGTH]
        taps = reference_taps(g, net)
        if kind == "real":
            # Limit all three arrays to the pilot fitting interval including spinup.
            k = REAL_CUT.stop
            with np.load(WORK / f"history/{g}.npz") as f:
                assert f["gauge"].item() == g
                time = f["time"][:k]
                weather = f["weather"][:k]
                observed = f["observed"][:k] * 3.6 / sum(net.area_km2)
            clock = pd.date_range(REAL_START, REAL_END, freq="h", inclusive="left")
            np.testing.assert_array_equal(clock.to_numpy(), time)
            truth = None
        else:
            clock = pd.date_range("2008-12-01", periods=LENGTH, freq="h")
            np.testing.assert_array_equal(clock.to_numpy(), time)
            with np.load(folder(kind) / f"{g}_teacher.npz") as labels:
                assert labels["gauge"].item() == g
                np.testing.assert_array_equal(labels["divide"], net.divide_ids)
                truth = labels["q"]
            with np.load(folder(kind) / f"{g}_outlet.npz") as labels:
                assert labels["gauge"].item() == g
                np.testing.assert_array_equal(labels["utc"], time)
                observed = labels["q"] * 3.6 / sum(net.area_km2)
        weather = np.broadcast_to(weather, (len(net), *weather.shape)).copy()
        if kind == "spatial":
            from spatial_rain import spatial_rainfall

            rain = weather[0, :, 0].copy()
            weather[:, :, 0] = spatial_rainfall(
                rain, a[:, 0], net.area_km2, contrast=0.8
            )
            np.testing.assert_allclose(
                w @ weather[:, :, 0], rain, rtol=1e-10, atol=1e-11
            )
        cases.append(Source(g, net, w, a, weather, time, taps, observed, truth))
    if kind != "real":
        q, _, error = rainfall_runoff(
            np.concatenate([c.weather for c in cases]),
            np.concatenate([c.attributes for c in cases]),
        )
        assert error < 1e-8
        np.testing.assert_array_equal(q, np.concatenate([c.truth for c in cases]))
    return cases


def parts(q):
    low, high = np.sqrt([0.001, 0.1])
    rem = np.maximum(q - low, 0)
    top = np.maximum(q - high, 0)
    return np.stack((q - rem, rem - top, top))


def projected(case, x, verify=False):
    """Per-divide output of the three response kernels before area aggregation."""
    y = fftconvolve(parts(x), case.taps, axes=-1)[:, :, : x.shape[1]].sum(0)
    assert y.min() > -1e-10
    y = y.clip(0)
    if verify:
        area = torch.from_numpy(case.weights[None])
        taps = torch.from_numpy(case.taps)
        operator = TravelProjection(area, taps, 168)
        source = torch.from_numpy(x)
        width = taps.shape[2] - 1
        for end in (width + 168, len(case.utc)):
            reference = (
                operator(source[:, end - 168 - width : end], 168)[0].detach().numpy()
            )
            np.testing.assert_allclose(
                case.direct(y)[end - 168 : end], reference, rtol=1.0e-6, atol=1.0e-8
            )
    return y


def load_weights(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    model = OWPLSTM(s["input_mean"], s["input_std"], s["output_mean"], s["output_std"])
    model.load_state_dict(s, strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def infer(cases, model, split):
    """Use the 504-hour unbroken replay ordering of recovery.evaluate()."""
    x = torch.from_numpy(np.concatenate([c.weather for c in cases]))
    a = torch.from_numpy(np.concatenate([c.attributes for c in cases]))
    state = None
    values = []
    for begin, end in ((0, split), (split, x.shape[1])):
        for i in range(begin, end, 504):
            q, state = model(x[:, i : min(end, i + 504)], a, state)
            values.append(q)
    out = torch.cat(values, dim=1)
    assert out.isfinite().all() and out.min() >= 0 and out.shape == x.shape[:2]
    return [q.numpy() for q in out.split([len(c.network) for c in cases], dim=0)]


def metrics(y, q):
    valid = np.isfinite(y)
    y = y[valid].astype(float)
    q = q[valid].astype(float)
    mse = np.mean((q - y) ** 2)
    return {
        "nse": 1.0 - mse / y.var(),
        "bias_pct": 100 * (q.sum() / y.sum() - 1.0),
        "rmse": np.sqrt(mse),
    }
