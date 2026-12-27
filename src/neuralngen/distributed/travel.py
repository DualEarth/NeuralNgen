"""A causal approximation to the channel used only for regional gradients.

Each response is measured from the hydraulic model at constant lateral loading.
The last hour's adjoint gives every upstream impulse response in one solve.
Frozen validation, reporting and inference still run the nonlinear solver.
"""

from __future__ import annotations

import math

import torch

# Local incremental discharge depth in mm/h, low to high. Each subcatchment
# contributes in proportion to its own area during hydraulic equilibration.
RATES = (0.01, 0.1, 1.0)
HORIZON = 336


def stationary_sensitivity(channel, areas, rate, horizon=HORIZON):
    """Return [reach, lag] derivatives in m³/s per m³/s. Lag zero acts now."""
    if (
        areas.shape != (channel.n_reaches,)
        or areas.dtype != torch.double
        or not torch.isfinite(areas).all()
        or (areas <= 0).any()
        or not math.isfinite(rate)
        or rate <= 0
        or type(horizon) is not int
        or horizon < 1
    ):
        raise ValueError("Supply positive areas, reference runoff and a lag count")
    uniform = areas[:, None] * rate / 3.6
    state = None
    with torch.no_grad():
        for block in range(1, 13):
            result = channel(uniform.repeat(1, 72), state)
            state = result.state
            ratio = result.discharge[channel.terminal, -12:].sum(0) / uniform.sum()
            error = float((ratio - 1).abs().max())
            if error < 1e-6:
                break
    with torch.enable_grad():
        lateral = uniform.repeat(1, horizon).requires_grad_()
        sol = channel(lateral, state)
        gauge = sol.discharge[channel.terminal].sum(0)
        (grad,) = torch.autograd.grad(gauge[-1], lateral)
    return grad.flip(-1), 72 * block, error


def unit_response(gradient, error):
    """Bound the projection to nonnegative unit-volume impulse responses."""
    if not math.isfinite(error) or not 0 <= error < 1e-3:
        raise ValueError("Reference discharge did not reach hydraulic equilibrium")
    if gradient.ndim != 2 or not gradient.numel() or not torch.isfinite(gradient).all():
        raise ValueError("Invalid hydraulic sensitivity")
    # Catch unresolved tails or unstable adjoints before normalization. Minor
    # negative lobes can come from wave interactions or local backwater.
    if (gradient.sum(1) - 1).abs().max() > 0.01 or (-gradient).clamp_min(0).sum(
        1
    ).max() > 0.05:
        raise ValueError("Unresolved or unstable hydraulic response")
    positive = gradient.clamp_min(0)
    return positive / positive.sum(1, keepdim=True)


def calibrate(study, channel):
    """Measure travel to the OWP closure. One observed outlet can span many faces."""
    if (
        len(study.gauges) != 1
        or sorted(study.gauges[0].faces) != torch.where(channel.terminal)[0].tolist()
    ):
        raise ValueError(
            "Regional travel measurement requires one complete outlet per study"
        )
    areas = torch.tensor(study.domain.network.area_km2, dtype=torch.double)
    responses = []
    audit = []
    for rate in RATES:
        grad, hours, error = stationary_sensitivity(channel, areas, rate)
        kernels = unit_response(grad, error)
        lag = kernels @ torch.arange(HORIZON, dtype=torch.double)
        responses.append(kernels)
        audit.append(
            {
                "location_id": study.gauges[0].location_id,
                "rate_mm_h": rate,
                "equilibration_h": hours,
                "relative_outlet_error": error,
                "max_volume_error": float((grad.sum(1) - 1).abs().max()),
                "max_negative_mass": float((-grad).clamp_min(0).sum(1).max()),
                "min_lag_h": float(lag.min()),
                "area_mean_lag_h": float(areas @ lag / areas.sum()),
                "max_lag_h": float(lag.max()),
            }
        )
    return torch.stack(responses), audit


def layers(depth):
    """Split a nonnegative input into increments with different transport speeds."""
    first, second = (math.sqrt(a * b) for a, b in zip(RATES, RATES[1:]))
    # Differences telescope to the original volume. relu has derivative zero
    # exactly at a knot, assigning the increment to just one adjacent layer.
    mid = (depth - first).relu()
    high = (depth - second).relu()
    return torch.stack((depth - mid, mid - high, high))


class TravelProjection:
    """Linear-time-history convolution per divide, then area summation per gauge.

    The leading lag history is valid input and receives gradients. Only the
    final target hours are returned. FFT padding need not include the full
    tail because circular wraparound affects only the discarded prefix.
    """

    def __init__(self, weights, kernels, width):
        if (
            weights.ndim != 2
            or kernels.ndim != 3
            or kernels.shape[:2] != (len(RATES), weights.shape[1])
            or kernels.shape[-1] < 1
            or not weights.numel()
            or type(width) is not int
            or width < 1
        ):
            raise ValueError("Expected upstream weights and three responses per divide")
        for tensor in (weights, kernels):
            if (
                not tensor.is_floating_point()
                or not torch.isfinite(tensor).all()
                or (tensor < 0).any()
                or not torch.allclose(
                    tensor.sum(-1),
                    torch.ones_like(tensor[..., 0]),
                    rtol=1e-6,
                    atol=1e-8,
                )
            ):
                raise ValueError(
                    "Expected nonnegative finite unit-volume responses and areas"
                )
        self.width = width
        self.prefix = kernels.shape[-1] - 1
        self.weights = weights.detach().double()
        self.size = 1 << (self.prefix + width - 1).bit_length()
        self.spectrum = torch.fft.rfft(
            kernels.detach().to(device=weights.device), n=self.size
        )

    def __call__(self, depth, target_hours):
        if (
            depth.ndim != 2
            or depth.shape[0] != self.weights.shape[1]
            or not 1 <= target_hours <= self.width
            or depth.shape[1] < self.prefix + target_hours
        ):
            raise ValueError("Need continuous preceding runoff for all target hours")
        x = depth[:, -(self.prefix + target_hours) :].to(self.spectrum.real.dtype)
        z = torch.fft.rfft(layers(x), n=self.size)
        out = torch.fft.irfft((z * self.spectrum).sum(0), n=self.size)
        return self.weights @ out[:, self.prefix : self.prefix + target_hours].double()
