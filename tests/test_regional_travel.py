"""Causal stage response, generated volume and per-divide credit."""

import numpy as np
import pytest
import torch

from neuralngen.distributed.travel import TravelProjection, layers, unit_response


def test_independent_delays_and_hour_zero():
    area = torch.tensor([[0.25, 0.75, 0], [0.0, 0.0, 1.0]], dtype=torch.double)
    kernels = torch.eye(3, dtype=torch.double)[[0, 2, 1]].expand(3, -1, -1)
    project = TravelProjection(area, kernels, 4)
    x = (torch.arange(18, dtype=torch.double).view(3, 6) + 0.1).requires_grad_()
    y = project(x, 4)
    expected = torch.stack((0.25 * x[0, 2:] + 0.75 * x[1, :4], x[2, 1:5]))
    torch.testing.assert_close(y, expected)
    y[0, 0].backward()
    truth = torch.zeros_like(x)
    truth[0, 2] = 0.25
    truth[1, 0] = 0.75
    torch.testing.assert_close(x.grad, truth, atol=1e-13, rtol=1e-13)
    with pytest.raises(ValueError, match="preceding"):
        project(x[:, 1:], 4)


def test_filter_matches_independent_convolution_and_gradient():
    rng = np.random.default_rng(23)
    taps = rng.uniform(size=(3, 7, 336))
    taps /= taps.sum(-1, keepdims=True)
    weights = rng.uniform(size=(2, 7))
    weights /= weights.sum(1, keepdims=True)
    project = TravelProjection(torch.from_numpy(weights), torch.from_numpy(taps), 168)
    raw = rng.lognormal(mean=-2, sigma=1.5, size=(7, 503))
    x = torch.tensor(raw, requires_grad=True)
    result = project(x, 167)
    assert result.shape == (2, 167)

    def reference(depth):
        low = np.minimum(depth, np.sqrt(0.001))
        mid = np.minimum(depth, np.sqrt(0.1))
        parts = (low, mid - low, depth - mid)
        q = np.stack(
            [
                sum(np.convolve(parts[r][i], taps[r, i]) for r in range(3))
                for i in range(len(depth))
            ]
        )
        return weights @ q[:, 336:503]

    np.testing.assert_allclose(
        result.detach().numpy(), reference(raw), rtol=1e-12, atol=1e-12
    )
    scale = rng.standard_normal(result.shape)
    (grad,) = torch.autograd.grad((result * torch.from_numpy(scale)).sum(), x)
    # Directional derivative from an independent double precision convolution.
    direction = rng.standard_normal(raw.shape)
    h = 1e-7
    expected = (reference(raw + h * direction) - reference(raw - h * direction)) / (
        2 * h
    )
    assert (grad.numpy() * direction).sum() == pytest.approx(
        (expected * scale).sum(), rel=1e-6, abs=1e-8
    )
    torch.testing.assert_close(
        grad[:, 0], torch.zeros_like(grad[:, 0]), atol=1e-12, rtol=0.0
    )


def test_impulse_conserves_each_inflow_and_all_lag_gradients():
    x = torch.tensor(
        [0.0, 0.001, 0.01, 0.1, 1.0, 10.0], dtype=torch.double, requires_grad=True
    )
    pieces = layers(x)
    assert (pieces >= 0).all()
    torch.testing.assert_close(pieces.sum(0), x)
    pieces.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    k = torch.tensor([[[0.4, 0.6]], [[0.6, 0.4]], [[0.9, 0.1]]], dtype=torch.double)
    y = TravelProjection(torch.ones(1, 1), k, 8)(
        torch.cat([x.new_zeros(1), x, x.new_zeros(2)])[None], 8
    )
    torch.testing.assert_close(y.sum(), x.sum())


def test_hydraulic_audit_precedes_normalization():
    p = torch.tensor([[0.7, 0.301, -0.001], [0.1, 0.2, 0.699]], dtype=torch.double)
    r = unit_response(p, 1e-5)
    assert r.min() == 0.0
    torch.testing.assert_close(r.sum(1), torch.ones(2, dtype=torch.double))
    with pytest.raises(ValueError, match="equilibrium"):
        unit_response(p, 0.4)
    with pytest.raises(ValueError, match="unstable"):
        unit_response(p * 0.5, 0.0)
    with pytest.raises(ValueError, match="unstable"):
        unit_response(torch.tensor([[-0.4, 1.4]]), 0.0)
    with pytest.raises(ValueError, match="unit-volume"):
        TravelProjection(torch.ones(1, 2), r[None].expand(3, -1, -1), 4)
