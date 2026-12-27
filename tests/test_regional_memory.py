"""Persistent recurrence over the OWP regional clock, with a known long memory."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.owp import OWPLSTM

PERIOD = slice(744, 744 + 24072)


@pytest.fixture
def response(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import response_fit

    return response_fit


def _pulse():
    """Two divides store different pulses in a cell with a two-year time constant."""
    model = OWPLSTM([0.0] * 4, [1.0] * 4, 0.0, 1.0, hidden_size=1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        # PyTorch gates are ordered input, forget, candidate, output.
        forget = math.exp(-1 / (2 * 365 * 24))
        model.network.lstm.bias_hh_l0[1] = math.log(forget / (1 - forget))
        model.network.lstm.weight_ih_l0[2, 0] = 1.0
        model.network.head.weight[0, 0] = 1.0
    weather = torch.zeros((2, PERIOD.stop, 2), dtype=torch.double)
    weather[:, 0, 0] = torch.tensor([1.0, 2.0])
    # Time is a tracer. Its weight is identically zero.
    weather[:, :, 1] = torch.arange(PERIOD.stop)
    attrs = torch.zeros((2, 2), dtype=torch.double)
    return model, weather, attrs


@pytest.mark.parametrize("physical", [False, True])
def test_regional_prefix_memory_and_gradient_horizon(response, physical, monkeypatch):
    """Forward states include the first pulse. Gradients stop at the cached state."""
    model, x, a = _pulse()
    x.requires_grad_()
    windows = training._training_windows(PERIOD)
    assert [w.stop - w.start for w in windows].count(167) == 120
    assert [w.stop - w.start for w in windows].count(168) == 24
    context = response.CONTEXT if physical else 0
    # Most hours deliberately have no target, including the entire first year.
    # An implementation that skips unscored history loses the pulse.
    observed = torch.full(
        (2, PERIOD.stop - PERIOD.start), torch.nan, dtype=torch.double
    )
    probes = [windows[-1], windows[-10], windows[-67]]
    expected_gradient = torch.zeros(PERIOD.stop, dtype=torch.bool)
    for cut in probes:
        observed[:, cut.start - PERIOD.start : cut.stop - PERIOD.start] = torch.tensor(
            [[1.0], [2.0]]
        )
        expected_gradient[cut.start - context : cut.stop] = True
    # Use distinct labels at both sites without changing which hours are active.
    observed[:, -1] = 3.0
    for cut in probes:
        assert cut.start - context > 365 * 24
    monkeypatch.setattr(response, "REFINEMENT", 1)
    monkeypatch.setattr(response, "PASSES", 1)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *_: None)
    if not physical:
        # Keep training mode, but make the analytical gradient support exact.
        model.network.dropout.p = 0.0
    original = model.signed_runoff
    visited = []

    def record(weather, attrs, state=None):
        if torch.is_grad_enabled():
            start = int(weather[0, 0, 1])
            stop = start + weather.shape[1]
            visited.append((start, stop))
            assert model.training and model.network.dropout.training == (not physical)
            assert state is not None and not any(z.requires_grad for z in state)
            hidden, cell = state
            expected = (
                0.5
                * torch.tanh(x[:, 0, 0].detach().float())
                * math.exp(-(start - 1) / (2 * 365 * 24))
            )
            # Repeated float32 forget multiplications accumulate rounding.
            torch.testing.assert_close(cell.flatten(), expected, rtol=0.002, atol=1e-7)
            torch.testing.assert_close(
                hidden.flatten(), 0.5 * cell.flatten().tanh(), rtol=1e-5, atol=1e-7
            )
        return original(weather, attrs, state)

    monkeypatch.setattr(model, "signed_runoff", record)
    kernels = None
    if physical:
        kernels = np.zeros((2, response.TAPS))
        kernels[:, 0] = 1.0
    history = response._fit_arrays(
        model, PERIOD, 101, x, a, torch.eye(2, dtype=torch.double), observed, kernels
    )
    assert history[0]["updates"] == len(probes)
    assert sorted(visited) == sorted((cut.start - context, cut.stop) for cut in probes)
    assert torch.equal(x.grad[:, :, 0] != 0, expected_gradient.expand(2, -1))
    assert not x.grad[:, :, 1].any()
