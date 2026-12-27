"""Frozen diagnostic of the local runoff signal in two outlet losses."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import owp_regional as regional
import pandas as pd
import torch
from fit_fdc import fdc_contribution
from independent import restore
from panels import OUT, PANELS, PLAN, panel_case
from spatial_rain import spatial_study

from neuralngen.distributed.optimization import loss_contribution

HERE = Path(__file__).resolve().parent
CACHE = OUT / "synthetic_spatial"


def build():
    plan = json.loads(PLAN.read_text())
    studies, kernels, truth = [], [], []
    stations = PANELS["pilot"][0]
    for g in stations:
        assert g in plan["train"] and g not in plan["holdout"]
        study, taps = panel_case(plan["train"][g], g, "year")
        study = spatial_study(study, contrast=0.8)
        train = study.train
        with np.load(CACHE / f"{g}_teacher.npz") as local:
            np.testing.assert_array_equal(
                local["divide"], study.domain.network.divide_ids
            )
            truth.append(torch.from_numpy(local["q"][:, : train.stop]))
        with np.load(CACHE / f"{g}_outlet.npz") as outlet:
            np.testing.assert_array_equal(
                outlet["utc"][: train.stop], study.domain.times[: train.stop].to_numpy()
            )
            obs = torch.full_like(study.observed, torch.nan)
            obs[0, train] = torch.from_numpy(outlet["q"][train])
        studies.append(replace(study, observed=obs))
        kernels.append(taps)

    assert all(s.train == train for s in studies)
    region = SimpleNamespace(studies=studies, first=studies[0], device="cpu")
    task = regional.Panel(region, torch.cat(kernels, 1))
    q = torch.cat(truth)
    assert q.isfinite().all() and q.min() >= 0 and (task.counts == 8736).all()
    assert len(task.windows) == 52 and task.router.prefix == 335
    assert (task.router.weights.gt(0).sum(0) == 1).all()
    return task, q, train


def losses(task, q, y):
    return tuple(
        len(task.windows) * fn(q, y, task.scale, task.counts)
        for fn in (loss_contribution, fdc_contribution)
    )


def oracle(task, error):
    weights = task.router.weights
    index = weights.argmax(0)
    centered = error - (weights @ error)[index]
    return tuple(
        (weights @ e.square() / task.scale.square()).mean() for e in (error, centered)
    )


def cosine(a, b):
    norm = a.norm() * b.norm()
    return ((a * b).sum() / norm).item() if norm > 0 else np.nan


def directions(residual, fdc):
    yield "residual", residual
    yield "light", residual + 0.1 * fdc
    yield "equal", residual + fdc
    yield "fdc", fdc


def compare(grad, residual, local, contrast):
    return {
        "norm": grad.norm().item(),
        "cos_residual": cosine(grad, residual),
        "cos_local": cosine(grad, local),
        "cos_contrast": cosine(grad, contrast),
    }


def redistribution(grad, error, area, active):
    """Hold every hourly upstream mean fixed and allow changes on active rows."""
    weights = area * active
    support = weights.sum(0)
    denominator = support.masked_fill(support == 0, 1)

    # Use an area-weighted squared depth budget. The steepest slope for
    # this metric divides the ordinary partial derivative by divide area share.
    def centered(z):
        c = z - (weights * z).sum(0) / denominator
        return weights.sqrt() * c

    slope = grad / area
    fixed = centered(slope)
    total = (weights.sqrt() * slope).square().sum()
    # A constant signal within each hour has no redistribution information.
    assert (fixed * weights.sqrt()).sum(0).abs().max() < 1e-10
    return {
        "fixed_mean_energy_fraction": (fixed.square().sum() / total).item(),
        "cos_fixed_mean": cosine(fixed, centered(error)),
    }


def summarize_depth(depth, truth, acc, weights, train, checkpoint):
    x = depth[:, train]
    e = x - truth[:, train]
    reference = pd.read_csv(
        CACHE / f"layers_101_{checkpoint}_evaluation.csv", dtype={"gauge": str}
    )
    rows = []
    for g, area in zip(PANELS["pilot"][0], weights, strict=True):
        keep = area > 0
        ref = reference[
            (reference.gauge == g)
            & (reference.period == "fit")
            & (reference.level == "divide")
        ]
        np.testing.assert_allclose(
            e[keep].square().mean(1).sqrt().numpy(), ref.rmse, atol=5e-5, rtol=1e-3
        )
        a = area[keep, None]
        active = x[keep] > 0
        err = e[keep]
        local = a * err * active
        contrast = a * (err - (a * err).sum(0)) * active
        for label, target in acc.items():
            residual, fdc = target[:, keep, train] * active
            for name, grad in directions(residual, fdc):
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "gauge": g,
                        "target": label,
                        "divides": len(a),
                        "active_frac": active.double().mean().item(),
                        "local_positive": int(((grad * local).sum(1) > 0).sum()),
                        "arm": name,
                        **compare(grad, residual, local, contrast),
                        **redistribution(grad, err, a, active),
                    }
                )
    return rows


def weight_rows(gradients, checkpoint, **keys):
    residual, fdc, local, contrast = gradients
    for name, grad in directions(residual, fdc):
        yield {
            "checkpoint": checkpoint,
            **keys,
            "arm": name,
            **compare(grad, residual, local, contrast),
        }


def run(checkpoint):
    torch.set_num_threads(1)
    task, truth, train = build()
    model = restore(CACHE / f"layers_101_{checkpoint}.pt").requires_grad_(True)
    state = task.initial_state(model)
    params = tuple(model.parameters())
    pooled = torch.zeros(4, sum(p.numel() for p in params), dtype=torch.float64)
    start = monotonic()
    depth = torch.zeros_like(truth)
    acc = {
        key: torch.zeros((2, *truth.shape), dtype=truth.dtype)
        for key in ("hydraulic", "projection")
    }
    rows = []
    for j, (w, y) in enumerate(zip(task.windows, task.labels, strict=True), 1):
        parts = []
        q, state = task.advance(model, w, state, observe=parts.append)
        (x,) = parts
        period = w.stop - w.start
        history = slice(w.start - regional.CONTEXT, w.stop)
        depth[:, w] = x.detach()[:, -period:]
        if j > 1:
            torch.testing.assert_close(
                x.detach()[:, -2 * period : -period].double(),
                depth[:, w.start - period : w.start],
                atol=2e-5,
                rtol=1e-4,
            )
        projection = task.router(truth[:, history], period)
        for i, obj in enumerate(losses(task, q, projection)):
            (dx,) = torch.autograd.grad(obj, x, retain_graph=True)
            acc["projection"][i, :, history] += dx
        # Oracle labels are used for evaluation only. No parameter is changed.
        objectives = losses(task, q, y) + oracle(
            task, x[:, -period:].double() - truth[:, w]
        )
        gradients = []
        for i, obj in enumerate(objectives):
            dx, *dp = torch.autograd.grad(
                obj, (x, *params), retain_graph=i + 1 < len(objectives)
            )
            if i < 2:
                acc["hydraulic"][i, :, history] += dx
            gradients.append(torch.cat([t.flatten() for t in dp]).double())
        pooled += torch.stack(gradients)
        rows.extend(weight_rows(gradients, checkpoint, week=j))
        if j == 1 or j % 10 == 0:
            print(checkpoint, j, round(monotonic() - start, 2), flush=True)
    pd.DataFrame(rows).to_csv(
        HERE / f"weights_{checkpoint}.csv", index=False, float_format="%.9g"
    )
    pd.DataFrame(weight_rows(pooled / len(task.windows), checkpoint)).to_csv(
        HERE / f"pooled_{checkpoint}.csv", index=False, float_format="%.9g"
    )
    by_gauge = summarize_depth(
        depth, truth, acc, task.router.weights, train, checkpoint
    )
    pd.DataFrame(by_gauge).to_csv(
        HERE / f"depth_{checkpoint}.csv", index=False, float_format="%.9g"
    )
    print("done", checkpoint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=int, choices=(25, 100))
    run(parser.parse_args().checkpoint)
