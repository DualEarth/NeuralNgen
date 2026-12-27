"""Compare one 8,736 h empirical distribution per basin with 52 weekly pairs."""

import argparse
from time import monotonic

import pandas as pd
import torch
from credit import (
    CACHE,
    HERE,
    build,
    cosine,
    losses,
    oracle,
    regional,
    restore,
    summarize_depth,
    weight_rows,
)
from fit_fdc import fdc_contribution
from summary import summarize

from neuralngen.training.loss import energy_distance


def score_fdc(task, q, y):
    """Return the full objective and dF/dq indexed by gauge and hour."""
    score = fdc_contribution(q, y, task.scale, task.counts)
    ref = torch.stack(
        [
            energy_distance(p[m], t[m]) / s
            for p, t, m, s in zip(q, y, y.isfinite(), task.scale[:, 0], strict=True)
        ]
    ).mean()
    torch.testing.assert_close(score, ref, rtol=1e-10, atol=1e-13)
    (grad,) = torch.autograd.grad(score, q)
    (check,) = torch.autograd.grad(ref, q)
    torch.testing.assert_close(grad, check, rtol=1e-10, atol=1e-13)
    return score.item(), grad


def frozen_outlets(task, model, truth):
    state = task.initial_state(model)
    output, projected = [], []
    for w in task.windows:
        q, state = task.advance(model, w, state)
        output.append(q.detach())
        projected.append(
            task.router(truth[:, w.start - regional.CONTEXT : w.stop], w.stop - w.start)
        )
    predictions = torch.cat(output, 1).requires_grad_(True)
    y = torch.cat(task.labels, 1)
    assert (y.isfinite().sum(1, keepdim=True) == task.counts).all()
    full_score, grad = score_fdc(task, predictions, y)
    _, control = score_fdc(task, predictions, torch.cat(projected, 1))
    return predictions.detach(), full_score, grad, control, projected


def run(checkpoint):
    torch.set_num_threads(1)
    task, truth, train = build()
    model = restore(CACHE / f"layers_101_{checkpoint}.pt").requires_grad_(True)
    start = monotonic()
    original, full_score, slope, control, projected = frozen_outlets(task, model, truth)
    print(checkpoint, "frozen", full_score, round(monotonic() - start, 1), flush=True)
    state = task.initial_state(model)
    params = tuple(model.parameters())
    n = len(task.windows)
    pooled = torch.zeros(5, sum(p.numel() for p in params), dtype=torch.float64)
    acc = {
        key: torch.zeros((3, *truth.shape), dtype=truth.dtype)
        for key in ("hydraulic", "projection")
    }
    depth = torch.zeros_like(truth)
    scores = torch.zeros(2, dtype=torch.float64)
    for j, (w, y, matched) in enumerate(
        zip(task.windows, task.labels, projected, strict=True), 1
    ):
        parts = []
        q, state = task.advance(model, w, state, observe=parts.append)
        (x,) = parts
        cut = slice(w.start - train.start, w.stop - train.start)
        history = slice(w.start - regional.CONTEXT, w.stop)
        torch.testing.assert_close(q, original[:, cut], rtol=0, atol=0)
        width = w.stop - w.start
        depth[:, w] = x.detach()[:, -width:]
        # Differentiate one full-record loss with the saved gauge derivatives.
        # The n factor cancels averaging over n windows below. The linear
        # form gives the gradient only, never the reported FDC objective.
        for i, obj in enumerate(
            (*losses(task, q, matched), n * (q * control[:, cut]).sum())
        ):
            (dx,) = torch.autograd.grad(obj, x, retain_graph=True)
            acc["projection"][i, :, history] += dx
        base = losses(task, q, y)
        scores += torch.stack(base).detach()
        reference = oracle(task, x[:, -width:].double() - truth[:, w])
        objectives = (*base, n * (q * slope[:, cut]).sum(), *reference)
        for i, obj in enumerate(objectives):
            dx, *dp = torch.autograd.grad(
                obj, (x, *params), retain_graph=i + 1 < len(objectives)
            )
            if i < 3:
                acc["hydraulic"][i, :, history] += dx
            pooled[i] += torch.cat([p.flatten() for p in dp]).double()
        if j == 1 or j % 10 == 0:
            print(checkpoint, j, round(monotonic() - start, 1), flush=True)
    pooled /= n
    scores /= n
    residual, weekly, _full, local, contrast = pooled
    rows = []
    depths = []
    summaries = []
    for i, period in [(1, "weekly"), (2, "full")]:
        rows.extend(
            weight_rows(
                (residual, pooled[i], local, contrast),
                checkpoint,
                period=period,
                residual_loss=scores[0].item(),
                fdc_loss=scores[1].item() if i == 1 else full_score,
                cos_fdc_to_weekly=cosine(pooled[i], weekly),
            )
        )
        selected = {key: t[[0, i]] / n for key, t in acc.items()}
        by_gauge = summarize_depth(
            depth, truth, selected, task.router.weights, train, checkpoint
        )
        depths.extend({"period": period, **r} for r in by_gauge)
        for target, group in pd.DataFrame(by_gauge).groupby("target"):
            for row in summarize(group, "gauge"):
                summaries.append(
                    {
                        "checkpoint": checkpoint,
                        "target": target,
                        "period": period,
                        **row,
                    }
                )
    # Original depth tables sum unscaled weekly derivatives. Here we give
    # both objectives the same full-pass units before computing their norms.
    for old, new, factor in [("pooled", rows, 1), ("depth", depths, n)]:
        expected = pd.read_csv(HERE / f"{old}_{checkpoint}.csv", dtype={"gauge": str})
        observed = pd.DataFrame(new).query("period=='weekly'")[expected.columns].copy()
        observed["norm"] *= factor
        pd.testing.assert_frame_equal(
            observed.reset_index(drop=True),
            expected,
            check_dtype=False,
            rtol=1e-6,
            atol=1e-8,
        )
    for name, table in [("weights", rows), ("depth", depths), ("summary", summaries)]:
        pd.DataFrame(table).to_csv(
            HERE / f"long_{name}_{checkpoint}.csv", index=False, float_format="%.9g"
        )
    print("done", checkpoint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=int, choices=(25, 100))
    run(parser.parse_args().checkpoint)
