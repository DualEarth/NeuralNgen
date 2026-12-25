"""Compare CUDA routing in basin groups and singly for 12 coastal meshes.

Only graph geometry and synthetic rain pulses enter this test. No runoff
model or station discharge values are loaded.
"""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.routing import SaintVenant, route_cuda_group
from neuralngen.distributed.training import _groups

HERE = Path(__file__).resolve().parent


def pulse(net):
    t = torch.arange(72, dtype=torch.double)
    v = t - torch.arange(len(net))[:, None] % 6
    depth = 0.01 + 0.7 * torch.exp(-((v - 7) ** 2) / 30)
    depth += 1.3 * torch.exp(-((v - 34) ** 2) / 8)
    return depth * torch.tensor(net.area_km2, dtype=torch.double)[:, None] / 3.6


def objective(mesh, output):
    q = output.discharge[mesh.terminal].sum(0)
    weight = 1.0 + torch.sin(torch.arange(q.numel(), dtype=q.dtype) / 3)
    return (weight * (q / q.detach().max()).square()).mean()


def verify(root):
    with (HERE / "data/geometry.csv").open() as stream:
        sites = list(csv.DictReader(stream))
    systems = []
    for site in sites:
        fabric = root / site["gauge"] / "inputs" / (site["gauge"] + ".gpkg")
        net = load_network(fabric, outlet=site["outlet"])
        assert len(net) == int(site["divides"])
        mesh = SaintVenant(net)
        mesh.prepare_cuda("cuda")
        systems.append(SimpleNamespace(name=site["gauge"], channel=mesh, q=pulse(net)))
    for num, group in enumerate(_groups(systems), 1):
        part = systems[group]
        meshes = [s.channel for s in part]
        laterals = [s.q.clone().requires_grad_() for s in part]
        results = route_cuda_group(meshes, laterals, [None] * len(meshes))
        loss = sum(objective(m, r) for m, r in zip(meshes, results))
        grads = torch.autograd.grad(loss, laterals)
        for s, out, grad in zip(part, results, grads):
            x = s.q.clone().requires_grad_()
            ref = s.channel(x, recompute=True)
            (dref,) = torch.autograd.grad(objective(s.channel, ref), x)
            assert out.steps == ref.steps
            errors = {}
            for key, a, b in [
                ("q_m3s", out.discharge, ref.discharge),
                ("depth_m", out.state.depth, ref.state.depth),
                ("velocity_ms", out.state.velocity, ref.state.velocity),
                ("gradient", grad, dref),
            ]:
                torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
                errors["max_diff_" + key] = (a - b).detach().abs().max().item()
            yield {
                "gauge": s.name,
                "group": num,
                "cells": len(s.channel.dx),
                "reaches": len(x),
                "hours": 72,
                "steps": out.steps,
                "sensitive": int((grad.abs().sum(1) > 0).sum()),
                "max_balance_m3": out.residual.abs().max().item(),
                **errors,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/ngen/coastal"))
    torch.set_num_threads(1)
    rows = list(verify(parser.parse_args().root))
    with (HERE / "data/pool.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
