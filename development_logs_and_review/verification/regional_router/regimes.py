"""Check every accepted hydraulic exchange in 41 source peak windows."""

import argparse
import csv
import time

import numpy as np
import torch
from events import HERE, OUT, Recorder, SaintVenant, sources, storm

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


class Diagnostics(Recorder):
    def __init__(self, net):
        super().__init__(net, proposal_factor=TRAINING_CFL_FACTOR)
        self.pending = None
        self.wet = self.flood = self.supercritical = 0.0
        self.forward_volume = self.reverse_volume = 0.0
        self.donors = self.depleted = self.hi_drain = 0
        self.vmax = self.hmax = self.frmax = self.err = 0.0
        self.index = torch.where(~self.outlet)[0]
        self.target = self.neighbour[self.index]

    def _step(self, h, u, source, dt):
        result = super()._step(h, u, source, dt)
        self.pending = h, u, source, dt, result[2]
        return result

    def _rate(self, h, u):
        n = len(self.durations)
        rate = super()._rate(h, u)
        if len(self.durations) > n:
            self.inspect(h, *self.pending)
        self.pending = None
        return rate

    def inspect(self, after, h, u, source, dt, q):
        # Independent signed cell ledger. Incoming faces may reverse.
        volume = self.area(h) * self.dx
        expected = (source - q).index_add_(0, self.target, q[self.index])
        residual = self.area(after) * self.dx - volume - dt * expected
        self.err = max(self.err, float(residual.abs().max()))
        drains = q.clamp_min(0).index_add_(
            0, self.target, (-q[self.index]).clamp_min(0)
        )
        active = (volume > 1e-8) & (drains > 0)
        fraction = torch.where(active, dt * drains / volume.clamp_min(1e-8), 0)
        self.hi_drain = max(self.hi_drain, float(fraction.max()))
        self.donors += int(active.sum())
        self.depleted += int((fraction >= 1 - 1e-10).sum())
        # Froude diagnostic at faces with donor depth >= 1 cm. Use the
        # upstream face's section for either sign, as in the numerical flux.
        depth = torch.where(u >= 0, h, h[self.neighbour])
        wet = depth >= 0.01
        top = torch.where(
            depth <= self.bank, self.width + 2 * self.bank_run * depth, self.full_width
        )
        c = (self.gravity * self.area(depth) / top).clamp_min(1e-18).sqrt()
        froude = torch.where(wet, u.abs() / c, 0)
        self.frmax = max(self.frmax, float(froude.max()))
        self.vmax = max(self.vmax, float(torch.where(wet, u.abs(), 0).max()))
        self.hmax = max(self.hmax, float(h.max()))
        self.wet += dt * int(wet.sum())
        self.flood += dt * int((wet & (depth > self.bank)).sum())
        self.supercritical += dt * int((froude > 1).sum())
        ends = q[self.last][~self.terminal]
        self.forward_volume += dt * float(ends.clamp_min(0).sum())
        self.reverse_volume += dt * float((-ends).clamp_min(0).sum())


@torch.no_grad()
def run(g, net):
    path = OUT / f"regime_{g}.npz"
    if path.exists():
        return
    x, _, _ = storm(g, net)
    state = SaintVenant(net)(x[:, :192]).state
    ch = Diagnostics(net)
    result = ch(x[:, 192:], state)
    assert len(ch.durations) == result.steps and ch.hi_drain <= 1 + 1e-8
    with np.load(OUT / f"controller_{g}.npz") as d:
        np.testing.assert_array_equal(
            result.discharge[ch.terminal].sum(0).numpy(), d["q995"]
        )
    stats = {
        "gauge": g,
        "cells": len(ch.dx),
        "steps": result.steps,
        "max_cell_error_m3": ch.err,
        "draining_cell_steps": ch.donors,
        "fully_drained": ch.depleted,
        "max_drain_fraction": ch.hi_drain,
        "max_speed_m_s": ch.vmax,
        "max_froude": ch.frmax,
        "max_depth_m": ch.hmax,
        "wet_face_hours": ch.wet / 3600,
        "overbank_face_hours": ch.flood / 3600,
        "supercritical_face_hours": ch.supercritical / 3600,
        "forward_internal_m3": ch.forward_volume,
        "reverse_internal_m3": ch.reverse_volume,
    }
    np.savez(path, **stats)
    print(time.strftime("%H:%M:%S", time.gmtime()), stats, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    i, n = args.part
    nets = sources()
    if args.collect:
        rows = []
        for g in nets:
            with np.load(OUT / f"regime_{g}.npz") as d:
                rows.append({k: d[k].item() for k in d})
        with (HERE / "regimes.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    else:
        with (HERE / "controller.csv").open() as fh:
            costs = {
                r["gauge"]: float(r["candidate_cpu_s"]) for r in csv.DictReader(fh)
            }
        for g in sorted(nets, key=lambda k: -costs[k])[i::n]:
            run(g, nets[g])
