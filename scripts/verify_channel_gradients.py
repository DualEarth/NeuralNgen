"""Measure outlet sensitivities on an upstream network using manufactured flow.

Finite differences perturb the physical inflow and rerun the adaptive clock.
The reverse calculation intentionally holds the accepted clock fixed. These
are diagnostics for that approximation, not a proof of differentiability.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.routing import SaintVenant


def verify(network, hours, *, device="cpu"):
    solver = SaintVenant(network)
    if device == "cuda":
        solver.prepare_cuda(device)
    area = torch.tensor(network.area_km2, dtype=torch.double)[:, None]
    t = torch.arange(hours, dtype=torch.double)[None, :]
    site = torch.arange(len(network))[:, None]
    phase = t - (site % 6)
    depth = 0.01 + 0.7 * torch.exp(-((phase - 7) ** 2) / 30)
    depth += 1.3 * torch.exp(-((phase - 34) ** 2) / 8)
    x = (depth * area / 3.6).requires_grad_()

    start = time.perf_counter()
    result = solver(x, recompute=True)
    terminal = [i for i, j in enumerate(network.downstream) if j == -1]
    outlet = result.discharge[terminal].sum(0)
    signal = outlet.detach()
    if signal.max() <= 0:
        raise RuntimeError("No measurable flow at outlet")
    weights = 1.0 + torch.sin(t / 3)
    loss = (weights * (outlet / signal.max()).square()).mean()
    loss.backward()
    duration = time.perf_counter() - start
    if not torch.isfinite(x.grad).all():
        raise RuntimeError("Nonfinite channel sensitivity")

    summary = {
        "device": device,
        "terminal_reaches": [network.reach_ids[i] for i in terminal],
        "reaches": len(network),
        "cells": solver.dx.numel(),
        "hours": hours,
        "steps": result.steps,
        "forward_and_backward_s": duration,
        "max_abs_balance_m3": result.residual.abs().max().item(),
        "peak_m3s": signal.max().item(),
        "reaches_with_gradient": int((x.grad.abs().sum(1) > 0).sum()),
    }
    print(json.dumps(summary), flush=True)
    tests = {}
    with torch.no_grad():
        for name, direction in (
            ("amplitude", x),
            ("second_storm", x * torch.exp(-((phase - 34) ** 2) / 8)),
            ("spatial", x * torch.cos(site.double())),
        ):
            adjoint = (direction * x.grad).sum().item()
            group = []
            for eps in (1e-3, 1e-5):
                values = []
                counts = []
                for sign in (1, -1):
                    out = solver(x + sign * eps * direction)
                    counts.append(out.steps)
                    q = out.discharge[terminal].sum(0)
                    values.append((weights * (q / signal.max()).square()).mean().item())
                fd = (values[0] - values[1]) / (2 * eps)
                scale = max(abs(adjoint), abs(fd), np.finfo(float).eps)
                group.append(
                    {
                        "epsilon": eps,
                        "fixed_clock": adjoint,
                        "finite_difference": fd,
                        "relative_error": abs(adjoint - fd) / scale,
                        "steps": counts,
                    }
                )
            tests[name] = group
            print(name, json.dumps(group), flush=True)
    summary["tests"] = tests
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fabric", type=Path)
    parser.add_argument("outlet")
    parser.add_argument("output", type=Path)
    parser.add_argument("--hours", type=int, default=168)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = load_network(args.fabric, outlet=args.outlet)
    report = verify(net, args.hours, device=args.device)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
