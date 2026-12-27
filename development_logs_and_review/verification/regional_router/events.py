"""Replay fixed source-basin storms on the production hydraulic solver, CPU only.

Run replay.py to save epoch 3 local runoff. Then run this script from the repo
root with PYTHONPATH=src and OPENBLAS_NUM_THREADS=1. No optimization, refitting
or holdout files. Per-event hydrographs go to runs/regional_router.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from neuralngen.distributed.fabric import CompoundSection, Network
from neuralngen.distributed.routing import SaintVenant

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "runs/owp_snow_distributed_v10"
OUT = ROOT / "runs/regional_router"
GAUGES = ("03455500", "02465493", "01137500", "11176400", "02297310", "02472000")
# Every finer exchange repeats the same constant hourly rates.
OPTIONS = {
    "production": (500, 3600, 0.4),
    "exchange600": (500, 600, 0.4),
    "exchange300": (500, 300, 0.4),
    "exchange60": (500, 60, 0.4),
    "exchange15": (500, 15, 0.4),
    "half_cfl": (500, 3600, 0.2),
    "grid250": (250, 3600, 0.4),
    "grid125": (125, 3600, 0.4),
    "rough075": (500, 3600, 0.4),
    "rough125": (500, 3600, 0.4),
    "place_head": (500, 3600, 0.4),
    "place_middle": (500, 3600, 0.4),
    "place_tail": (500, 3600, 0.4),
}


class Recorder(SaintVenant):
    """Record accepted steps and retries without changing production advancement."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_stats()

    def reset_stats(self):
        self.dt = None
        self.retries = 0
        self.durations = []
        self.coefficients = []

    def _step(self, h, u, source, dt):
        assert self.dt is None and 0 < dt <= 120
        self.dt = float(dt)
        return super()._step(h, u, source, dt)

    def _rate(self, h, u):
        rate = super()._rate(h, u)
        if self.dt is None:
            self.prior_rate = rate
        else:
            if self.dt * rate <= self.courant * (1 + 1e-10):
                self.durations.append(self.dt)
                self.coefficients.append(self.dt * max(self.prior_rate, rate))
                self.prior_rate = rate
            else:
                self.retries += 1
            self.dt = None
        return rate


def sources():
    meta = json.loads((SOURCE / "study.json").read_text())
    assert (
        meta["fingerprint"]
        == "c6248b5f30cfd98acfed96d4fcdf292b46a2f135b6a88cd4c00708fff25be766"
    )
    basins = meta["basins"]
    assert len(basins) == 41
    result = {}
    for b in basins:
        g = b["camels_hourly"]["gauge_id"]
        raw = b["network"]
        net = Network(**dict(raw, section=CompoundSection(**raw["section"])))
        (gauge,) = b["gauges"]
        ix = np.flatnonzero(np.array(net.downstream) == -1)
        np.testing.assert_array_equal(sorted(gauge["faces"]), ix)
        assert all(net.nexus_ids[i] == gauge["location_id"] for i in ix)
        np.testing.assert_allclose(sum(net.area_km2), gauge["area_km2"])
        assert g not in result
        result[g] = net
    return result


def choose_hour(local_file, level):
    d = local_file["direct"]
    lo, hi = 744 + 192, 24816 - 120
    if level == "peak":
        return lo + int(np.argmax(d[lo:hi]))
    if level == "typical":
        # Choose a common positive-flow hour sufficiently large to suppress
        # numerical noise in the response to a small fraction of that flow.
        x = d[lo:hi]
        median = np.median(x[x > 0.01 * x.max()])
        return lo + int(np.argmin(abs(x - median)))
    raise ValueError(level)


def forcing(g, net, level, warm=192):
    with np.load(ROOT / f"runs/regional_v11/e3/{g}_local.npz") as d:
        assert d["gauge"] == g
        assert (
            str(d["digest"])
            == "b86a02cd527121254a5ed792db116e50c19a975dbbf4dbacda4de3d3c8600afe"
        )
        np.testing.assert_array_equal(net.divide_ids, d["divide"])
        t = choose_hour(d, level)
        sl = slice(t - warm, t + 120)
        x = d["local"][:, sl] * np.array(net.area_km2)[:, None] / 3.6
        np.testing.assert_allclose(x.sum(0), d["direct"][sl])
        assert np.isfinite(x).all() and x.min() >= 0 and x[:, warm].sum() > 0
        return torch.tensor(x), t, d["time"][sl], str(d["digest"])


def storm(gauge, net):
    """The largest fitting-period local peak with full surrounding support."""
    x, index, times, _ = forcing(gauge, net, "peak")
    return x, index, times


def scaled_roughness(net, factor):
    """Change both channel and overbank roughness by the same relative amount."""
    section = replace(
        net.section, floodplain_n=tuple(np.array(net.section.floodplain_n) * factor)
    )
    return replace(
        net, manning_n=tuple(np.array(net.manning_n) * factor), section=section
    )


def time_summary(ch, result, hours):
    dt = np.array(ch.durations)
    assert len(dt) == result.steps and ch.dt is None
    np.testing.assert_allclose(dt.sum(), hours * 3600, atol=1e-6, rtol=1e-11)
    assert max(ch.coefficients) <= ch.courant * (1 + 1e-10)
    return {
        "steps": result.steps,
        "retries": ch.retries,
        "dt_min": dt.min(),
        "dt_mean": dt.mean(),
        "dt_median": np.median(dt),
        "dt_max": dt.max(),
        "cfl_max": max(ch.coefficients),
        "balance_m3": result.residual.abs().max().item(),
    }


@torch.no_grad()
def run(gauge, variant, net):
    path = OUT / f"{gauge}_{variant}.npz"
    if path.is_file():
        return
    dx, interval, courant = OPTIONS[variant]
    x, peak, times = storm(gauge, net)
    if variant.startswith("rough"):
        net = scaled_roughness(net, int(variant[5:]) / 100)
    ch = Recorder(net, cell_length_m=dx)
    if variant.startswith("place_"):
        # The perturbation changes only where a fixed total per reach enters.
        first = torch.cat((ch.last.new_zeros(1), ch.last[:-1] + 1))
        ch.fraction.zero_()
        if variant == "place_head":
            ch.fraction[first] = 1
        elif variant == "place_tail":
            ch.fraction[ch.last] = 1
        else:
            ch.fraction[(first + ch.last) // 2] += 0.5
            ch.fraction[(first + ch.last + 1) // 2] += 0.5
        assert torch.all(
            torch.zeros_like(x[:, 0]).index_add_(0, ch.reach, ch.fraction) == 1
        )
    ch.courant = courant
    start = time.perf_counter()
    warm = ch(x[:, :168])
    before = ch.storage(warm.state).item()
    ch.reset_stats()
    n = 3600 // interval
    event = x[:, 168:].repeat_interleave(n, 1)
    result = ch(event, warm.state, seconds=interval)
    stats = time_summary(ch, result, 144)
    q = result.discharge[ch.terminal].sum(0).view(-1, n).mean(1).numpy()
    after = ch.storage(result.state).item()
    local = x[:, 168:].sum(0).numpy()
    budget = (q.sum() - local.sum()) * 3600 + after - before
    assert abs(budget) < 1e-4
    elapsed = time.perf_counter() - start
    np.savez(
        path,
        time=times[168:],
        local=local,
        q=q,
        peak_index=peak,
        cells=len(ch.dx),
        before=before,
        after=after,
        budget=budget,
        **stats,
    )
    print(
        time.strftime("%H:%M:%S", time.gmtime()),
        gauge,
        variant,
        f"cells={len(ch.dx)} peak={q.max():.4f} m3/s at {q.argmax() - 24}h",
        f"dt={stats['dt_mean']:.2f}s retries={ch.retries} runtime={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+", default=GAUGES)
    parser.add_argument("--variant", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    networks = sources()
    for kind in args.variant:
        for site in args.gauge:
            run(site, kind, networks[site])
