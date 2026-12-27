"""Shared residual objective and the OWP pilot's runoff initialization."""

from __future__ import annotations

import time

import torch


def learning_rate(epoch):
    return 0.001 if epoch <= 2 else (0.0008 if epoch <= 4 else 0.0005)


def loss_contribution(p, y, scales, counts):
    # Summing over windows recovers the mean of full-record per-gauge losses.
    errors = (p - y).masked_fill(~torch.isfinite(y), 0) / scales
    return (errors.square().sum(1, keepdim=True) / counts).mean()


def upstream_weights(studies):
    """Map incremental divide depths to the mean depth upstream of each gauge."""
    weights = torch.zeros(
        sum(len(s.gauges) for s in studies),
        sum(len(s.domain.network) for s in studies),
        dtype=torch.double,
    )
    row = start = 0
    for study in studies:
        net = study.domain.network
        areas = torch.tensor(net.area_km2, dtype=torch.double)
        for g in study.gauges:
            # Reaches are in upstream-to-downstream order. A divide contributes
            # separately to each nested gauge downstream of its outlet.
            mask = [False] * len(net)
            for i in g.faces:
                mask[i] = True
            for i in reversed(range(len(net))):
                j = net.downstream[i]
                if j >= 0 and mask[j]:
                    mask[i] = True
            weights[row, start : start + len(net)] = (
                areas * torch.tensor(mask) / g.area_km2
            )
            row += 1
        start += len(net)
    if not (weights.sum(1) - 1).abs().lt(1e-8).all():
        raise ValueError("Gauge upstream areas disagree with network topology")
    return weights


def initialize_runoff(model, studies, windows, epochs):
    """Fit signed local depth against outlet depths before routed optimization.

    Only fitting labels enter. This temporary objective omits channel storage
    and travel time. It gives the linear head a gradient even for negative
    initial predictions. All subsequent channel inputs use the OWP clamp.
    """
    device = model.input_mean.device
    period = studies[0].train
    weights = upstream_weights(studies).to(device)
    attributes = torch.cat([s.domain.attributes for s in studies]).to(device)
    targets = torch.cat(
        [s.observed[:, period] * 3.6 / s._gauge_areas()[:, None] for s in studies]
    )

    def weather(window):
        # Bound resident forcing memory by a single window across the region.
        return torch.cat([s.domain.forcing[:, window] for s in studies]).to(device)

    history = []
    for row in signed_epochs(
        model,
        windows,
        epochs,
        weather=weather,
        attributes=attributes,
        weights=weights,
        targets=targets,
        scales=model.output_std,
    ):
        history.append(row)
        print(
            f"Runoff initialization {row['epoch']}/{epochs}, mean loss {row['mean_loss']:.6g}",
            flush=True,
        )
    return history


def signed_epochs(
    model, windows, epochs, *, weather, attributes, weights, targets, scales
):
    """Yield one completed pass of the common local depth optimizer.

    The regional initializer uses upstream area fractions. The matched pilot
    control uses an identity matrix for one prediction per watershed. Both
    supply a CPU target array cropped to the fitting windows, in mm/h.
    """
    device = model.input_mean.device
    start_hour = windows[0].start
    counts = targets.isfinite().sum(1, keepdim=True).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    width = max(w.stop - w.start for w in windows)

    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        rate = learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.eval()
        state = None
        with torch.no_grad():
            for i in range(0, start_hour, width):
                warm = slice(i, min(start_hour, i + width))
                _, state = model.signed_runoff(weather(warm), attributes, state)
        model.train()
        losses = []
        for w in windows:
            y = targets[:, w.start - start_hour : w.stop - start_hour]
            active = bool(y.isfinite().any())
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(active):
                q, state = model.signed_runoff(weather(w), attributes, state)
            state = tuple(v.detach() for v in state)
            if not active:
                continue
            estimate = weights @ q.double()
            loss = len(windows) * loss_contribution(
                estimate, y.to(device), scales, counts
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite runoff initialization loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.detach())
        mean_loss = torch.stack(losses).sum().item() / len(windows)
        optimizer.zero_grad(set_to_none=True)
        yield {
            "epoch": epoch,
            "learning_rate": rate,
            "updates": len(losses),
            "mean_loss": mean_loss,
            "seconds": time.monotonic() - start,
        }
