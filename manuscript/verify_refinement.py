"""Measure dependence of outlet flows and runoff gradients on maximum cell length."""

import argparse
import csv
from pathlib import Path

import torch
from verify_pool import pulse

from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.routing import SaintVenant

HERE = Path(__file__).resolve().parent
OUTLETS = {"carmel": "wb-3326500", "arroyo_seco": "nex-3333054"}


def solve(net, spacing, scale, device):
    mesh = SaintVenant(net, cell_length_m=spacing)
    if device == "cuda":
        mesh.prepare_cuda(device)
    x = pulse(net).requires_grad_()
    result = mesh(x, recompute=True)
    outlet = result.discharge[mesh.terminal].sum(0)
    if scale is None:
        scale = outlet.detach().max()
    t = torch.arange(72, dtype=outlet.dtype)
    loss = ((1 + torch.sin(t / 3)) * (outlet / scale).square()).mean()
    (grad,) = torch.autograd.grad(loss, x)
    if not torch.isfinite(grad).all() or not torch.isfinite(outlet).all():
        raise ValueError("Nonfinite result")
    return (
        {
            "spacing_m": spacing,
            "cells": len(mesh.dx),
            "steps": result.steps,
            "peak_m3s": outlet.max().item(),
            "peak_hour": outlet.argmax().item(),
            "max_balance_m3": result.residual.abs().max().item(),
        },
        outlet.detach(),
        grad,
    )


def refine(data, device):
    for name, key in OUTLETS.items():
        net = load_network(data / name / "inputs" / (name + ".gpkg"), outlet=key)
        reference_q = reference_grad = None
        for spacing in [125, 250, 500, 1000]:
            scale = reference_q.max() if reference_q is not None else None
            row, q, grad = solve(net, spacing, scale, device)
            if reference_q is None:
                reference_q, reference_grad = q, grad
            hydro = 100 * (q - reference_q).abs().sum() / reference_q.abs().sum()
            relative = (
                100
                * torch.linalg.vector_norm(grad - reference_grad)
                / torch.linalg.vector_norm(reference_grad)
            )
            yield {
                "basin": name,
                "device": device,
                **row,
                "outlet_l1_pct": float(hydro),
                "gradient_l2_pct": float(relative),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(refine(args.data, args.device))
    with (HERE / "data/refinement.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
