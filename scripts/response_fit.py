"""Residual-only runoff fitting experiment on hourly training panels."""

import math
import time

import numpy as np
import torch

from neuralngen.distributed.optimization import loss_contribution, upstream_weights
from neuralngen.distributed.training import _chunks, _training_windows

PASSES = 144
REFINEMENT = 18
CONTEXT = 168
TAPS = 48
MILESTONES = (PASSES // 2, PASSES, PASSES + REFINEMENT)


def estimate_filters(direct, routed):
    """Fit causal, unit-volume kernels from two simulations at the same weights.

    Each row describes one gauge in the actual network order. Kernel column
    zero acts on the current hour. Only full 48-hour histories enter the fit.
    """
    from scipy.optimize import nnls

    if direct.ndim != 2 or direct.shape != routed.shape or direct.shape[1] < TAPS:
        raise ValueError("Expected paired simulated gauge series with 48 hours or more")
    if not np.isfinite(direct).all() or not np.isfinite(routed).all():
        raise ValueError("Nonfinite simulated depth in the timing fit")
    filters = []
    for x, y in zip(direct, routed):
        design = np.lib.stride_tricks.sliding_window_view(x, TAPS)[:, ::-1]
        kernel, _ = nnls(design, y[TAPS - 1 :])
        volume = kernel.sum()
        if not 0 < volume < np.inf:
            raise ValueError("Cannot estimate travel time from an inactive network")
        filters.append(kernel / volume)
    return np.stack(filters)


def _filtered_depth(depth, weights, taps):
    """Convolve depth after clipping each divide. Score only the target week."""
    # unfold runs from oldest to newest. The first 47 terms use simulated
    # runoff in the preceding week, including at the first training boundary.
    history = weights @ depth[:, CONTEXT - TAPS + 1 :].double()
    return (history.unfold(1, TAPS, 1) * taps.flip(-1)[:, None, :]).sum(-1)


@torch.no_grad()
def _initial_states(model, weather, attributes, windows):
    """Take each window's state from one uninterrupted chronological replay."""
    model.eval()
    state = None
    for cut in _chunks(0, windows[0].start):
        _, state = model.signed_runoff(weather[:, cut], attributes, state)
    states = [state]
    for cut in windows[:-1]:
        _, state = model.signed_runoff(weather[:, cut], attributes, state)
        states.append(state)
    return states


def warm_start(model, studies, seed):
    """Fit signed area means using a single pooled training-depth deviation."""
    return _fit(model, studies, seed)


def refine(model, studies, seed, kernels):
    """Fit physical depth with one fixed channel response per gauge."""
    return _fit(model, studies, seed, kernels)


def _aligned_period(studies):
    if not studies:
        raise ValueError("Supply at least one training network")
    period = studies[0].train
    if any(s.train != period for s in studies):
        raise ValueError("Panel studies must have the same fitting offsets")
    # Water years can differ between archives. Each joint step must still
    # represent the same calendar hours, including any leap day.
    reference = studies[0].domain.times[: period.stop]
    for s in studies[1:]:
        clock = s.domain.times[: period.stop]
        if any(
            not getattr(clock, key).equals(getattr(reference, key))
            for key in ("month", "day", "hour")
        ):
            raise ValueError("Panel hours must agree in month, day and hour")
    return period


def _fit(model, studies, seed, kernels=None, *, checkpoint=None, on_pass=None):
    """Fit one shared projection on synchronized *offsets* in the training clocks.

    Rows always retain their own history. Each step sees one week of every
    upstream divide. Shuffling only changes the order of weekly targets.
    This short benchmark keeps the fitting weather resident on the device.
    """
    period = _aligned_period(studies)
    device = model.input_mean.device
    weather = torch.cat([s.domain.forcing[:, : period.stop] for s in studies]).to(
        device
    )
    attributes = torch.cat([s.domain.attributes for s in studies]).to(device)
    weights = upstream_weights(studies).to(device)
    targets = torch.cat([s.observed_depth()[:, period] for s in studies])
    return _fit_arrays(
        model,
        period,
        seed,
        weather,
        attributes,
        weights,
        targets,
        kernels,
        checkpoint=checkpoint,
        on_pass=on_pass,
    )


def _fit_arrays(
    model,
    period,
    seed,
    weather,
    attributes,
    weights,
    targets,
    kernels=None,
    *,
    checkpoint=None,
    on_pass=None,
):
    """Fit one stage. Restore optimizer and permutation only within that stage."""
    device = model.input_mean.device
    windows = _training_windows(period)
    counts = targets.isfinite().sum(1, keepdim=True)
    if not counts.all():
        raise ValueError("Each gauge needs observed training runoff")
    # Determine missing weeks once on the host to avoid synchronizing CUDA
    # at every step. Still replay their weather when rebuilding the cache.
    labels = [
        targets[:, cut.start - period.start : cut.stop - period.start]
        for cut in windows
    ]
    active = [bool(y.isfinite().any()) for y in labels]
    labels = [y.to(device) for y in labels]
    counts = counts.to(device)
    taps = None
    scale = model.output_std
    passes, maximum = PASSES, 0.002
    replay = samples = windows
    if kernels is not None:
        taps = torch.as_tensor(kernels, device=device, dtype=torch.double)
        if (
            taps.shape != (len(targets), TAPS)
            or period.start < CONTEXT
            or not (taps >= 0).all()
            or not torch.allclose(taps.sum(1), torch.ones_like(taps[:, 0]))
        ):
            raise ValueError(
                "Require one unit-volume kernel per gauge and a week of spin-up"
            )
        passes, maximum = REFINEMENT, 0.0002
        scale = (
            torch.stack(
                [row[row.isfinite()].std(unbiased=False) for row in targets.to(device)]
            )[:, None]
            + 0.01
        )
        replay = [slice(w.start - CONTEXT, w.stop - CONTEXT) for w in windows]
        samples = [slice(w.start - CONTEXT, w.stop) for w in windows]
    optimizer = torch.optim.Adam(model.parameters())
    # Use a private permutation stream independent of dropout and initialization.
    order = torch.Generator().manual_seed(seed + 701)
    start_pass = 0
    if checkpoint is not None:
        start_pass = checkpoint["pass"]
        if not 0 <= start_pass <= passes:
            raise ValueError("Invalid runoff pass in checkpoint")
        optimizer.load_state_dict(checkpoint["optimizer"])
        order.set_state(checkpoint["order"])
    history = []
    for epoch in range(start_pass, passes):
        start = time.monotonic()
        phase = (1 + math.cos(math.pi * epoch / passes)) / 2
        rate = maximum * (0.05 + 0.95 * phase)
        for group in optimizer.param_groups:
            group["lr"] = rate
        states = _initial_states(model, weather, attributes, replay)
        losses, norms = [], []
        model.train()
        if taps is not None:
            model.network.dropout.eval()
        for i in torch.randperm(len(windows), generator=order).tolist():
            if not active[i]:
                continue
            optimizer.zero_grad(set_to_none=True)
            x = weather[:, samples[i]]
            if taps is None:
                depth, _ = model.signed_runoff(x, attributes, states[i])
                pred = weights @ depth.double()
            else:
                depth, _ = model(x, attributes, states[i])
                pred = _filtered_depth(depth, weights, taps)
            loss = len(windows) * loss_contribution(pred, labels[i], scale, counts)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.detach())
            norms.append(norm)
        mean = torch.stack(losses).sum().item() / len(windows)
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite training residual")
        history.append(
            {
                "pass": epoch + 1,
                "rate": rate,
                "updates": len(losses),
                "mean_loss": mean,
                "clipped": int((torch.stack(norms) > 1).sum().item()),
                "seconds": time.monotonic() - start,
            }
        )
        if on_pass is not None:
            on_pass(history[-1], optimizer, order)
        elif (epoch + 1) % 12 == 0 or epoch + 1 == passes:
            print(
                f"Runoff pass {epoch + 1}/{passes}, online loss {mean:.5f}", flush=True
            )
    optimizer.zero_grad(set_to_none=True)
    model.train()
    return history
