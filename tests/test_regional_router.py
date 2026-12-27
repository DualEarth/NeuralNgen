"""Short-reach timing and conservation tests for hourly runoff forcing."""

from types import SimpleNamespace

import pytest
import torch

from neuralngen.distributed.routing import (
    TRAINING_CFL_FACTOR,
    SaintVenant,
    route_cuda_group,
)


def _channel(confluence=False, **kwargs):
    downstream = (2 if confluence else 1, 2, 3, 4, 5, 6, 7, -1)
    network = SimpleNamespace(
        downstream=downstream,
        length_m=[180.0] * 8,
        width_m=[5.0] * 8,
        slope=[0.01] * 8,
        manning_n=[0.025] * 8,
    )
    return SaintVenant(network, **kwargs)


@pytest.mark.parametrize("confluence", [False, True])
def test_one_hour_pulse_crosses_several_nexuses(confluence):
    channel = _channel(confluence)
    x = torch.zeros((8, 1), dtype=torch.double)
    heads = 2 if confluence else 1
    x[:heads] = 4.0 / heads
    result = channel(x)
    # Empty channels. The sole source is 1.26 or 1.44 km of reach length
    # from the outlet, including the reach receiving the distributed source.
    assert 0.70 < result.discharge[-1, 0].item() / 4 < 0.90
    assert result.steps >= 30
    if confluence:
        torch.testing.assert_close(result.discharge[0], result.discharge[1])

    # A cut at any face, including both branches at a confluence, accounts
    # for all water upstream of it without relying on solver link indices.
    storage = (result.state.depth * 5 * 180).cumsum(0)
    transfer = result.discharge[:, 0] * 3600
    if confluence:
        transfer = transfer.clone()
        transfer[1] += transfer[0]
    expected = x[:, 0].cumsum(0) * 3600
    torch.testing.assert_close(storage + transfer, expected, atol=1e-8, rtol=0)


def test_five_minute_exchange_does_not_insert_one_delay_per_reach():
    channel = _channel()
    x = torch.zeros((8, 1), dtype=torch.double)
    x[0] = 4.0
    hourly = channel(x)
    five_min = channel(x.expand(-1, 12), seconds=300.0)
    # Same constant lateral rates, different exchange boundaries. At steady
    # outflow the cumulative first-hour transfer is set by final storage.
    assert five_min.discharge[-1, 0] < five_min.discharge[-1, -1]
    assert five_min.discharge[-1, -1] == pytest.approx(4.0, rel=1e-6)
    torch.testing.assert_close(
        five_min.discharge.mean(dim=1), hourly.discharge[:, 0], atol=1e-6, rtol=0
    )


def test_first_hour_receives_upstream_runoff_gradient():
    channel = _channel()
    x = torch.zeros((8, 1), dtype=torch.double)
    x[0] = 4.0
    x.requires_grad_()
    q = channel(x).discharge[-1, 0]
    (gradient,) = torch.autograd.grad(q, x)
    assert 0.6 < gradient[0, 0] < gradient[-1, 0] <= 1.0
    step = torch.zeros_like(x)
    step[0] = 1e-3
    with torch.no_grad():
        forward = channel(x + step).discharge[-1, 0]
        backward = channel(x - step).discharge[-1, 0]
    torch.testing.assert_close(
        gradient[0, 0], (forward - backward) / 2e-3, rtol=5e-4, atol=1e-6
    )


@pytest.mark.parametrize("bad", [True, None, 0.0, -1, 1.05, float("nan"), float("inf")])
def test_invalid_cfl_proposals_are_rejected(bad):
    with pytest.raises(ValueError, match="CFL proposal"):
        _channel(proposal_factor=bad)


def test_training_clock_reduces_trial_work_and_preserves_the_cfl_limit(monkeypatch):
    x = torch.zeros((8, 1), dtype=torch.double)
    x[0] = 4

    def run(channel):
        attempts = []
        step = channel._step

        def trace(h, u, source, dt):
            hn, un, flux = step(h, u, source, dt)
            assert dt <= 120
            assert dt * channel._rate(h, u) <= 0.4 * (1 + 1e-10)
            attempts.append(dt * channel._rate(hn, un))
            return hn, un, flux

        monkeypatch.setattr(channel, "_step", trace)
        out = channel(x)
        assert out.steps == sum(c <= 0.4 * (1 + 1e-10) for c in attempts)
        return out, len(attempts)

    legacy = _channel()
    assert legacy.proposal_factor == 1.0
    original, work = run(legacy)
    explicit = _channel(proposal_factor=1.0)(x)
    torch.testing.assert_close(original, explicit, rtol=0, atol=0)
    candidate = _channel(proposal_factor=TRAINING_CFL_FACTOR)
    accelerated, reduced = run(candidate)
    assert reduced < work
    torch.testing.assert_close(
        accelerated.discharge, original.discharge, rtol=1e-6, atol=1e-9
    )
    assert torch.all(accelerated.discharge > 0)


def test_training_clock_is_fixed_during_cpu_gradient_replay():
    channel = _channel(proposal_factor=TRAINING_CFL_FACTOR)
    x = torch.zeros((8, 2), dtype=torch.double)
    x[0] = torch.tensor([3.0, 1.0])
    x.requires_grad_()
    reference = channel(x, seconds=450)
    expected = torch.autograd.grad(reference.discharge[-1].sum(), x)[0]
    replay = channel(x, seconds=450, recompute=True)
    with pytest.raises(AttributeError, match="proposal_factor"):
        channel.proposal_factor = 1.0
    replay.discharge[-1].sum().backward()
    torch.testing.assert_close(replay, reference, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routing required")
def test_cuda_group_replays_each_mesh_with_its_own_clock():
    pytest.importorskip("cuda.bindings")
    factors = (1.0, TRAINING_CFL_FACTOR)
    engines = [_channel(proposal_factor=f) for f in factors]
    x = torch.full((8, 2), 0.2, dtype=torch.double, requires_grad=True)
    reference = [channel(x, seconds=450) for channel in engines]
    assert reference[0].steps != reference[1].steps or not torch.equal(
        reference[0].discharge, reference[1].discharge
    )
    for channel in engines:
        channel.prepare_cuda(torch.device("cuda"))
    group = route_cuda_group(engines, [x, x], [None, None], seconds=450)
    for expected, actual in zip(reference, group):
        assert expected.steps == actual.steps
        torch.testing.assert_close(
            actual.discharge, expected.discharge, rtol=1e-9, atol=1e-10
        )
        torch.testing.assert_close(actual.state, expected.state, rtol=1e-9, atol=1e-10)

    def gradient(results):
        target = sum(r.discharge.square().sum() for r in results)
        return torch.autograd.grad(target, x)[0]

    torch.testing.assert_close(
        gradient(group), gradient(reference), rtol=1e-8, atol=1e-10
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routing required")
def test_cuda_replay_rejects_a_changed_clock_even_with_equal_step_counts():
    pytest.importorskip("cuda.bindings")
    channel = _channel(proposal_factor=TRAINING_CFL_FACTOR)
    channel.prepare_cuda(torch.device("cuda"))
    x = torch.ones((8, 1), dtype=torch.double, requires_grad=True)
    out = channel(x, seconds=2)
    channel._cuda_mesh.proposal_factor = 1.0
    with pytest.raises(RuntimeError, match="CUDA mesh changed"):
        out.discharge.sum().backward()
