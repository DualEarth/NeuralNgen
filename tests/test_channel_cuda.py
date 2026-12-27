"""CUDA hydraulic transfer and derivatives against the eager CPU equations."""

from types import SimpleNamespace

import pytest
import torch

from neuralngen.distributed.routing import ChannelState, SaintVenant

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA routing"
)


def _network(compound=True, n=3):
    # Two confluences, one isolated outlet and unequal sections in longer graphs.
    nodes = list(range(1, n)) + [-1]
    nodes[0] = 2
    if n > 6:
        nodes[2], nodes[-4] = 4, -1
    graph = SimpleNamespace(
        downstream=nodes,
        length_m=[800 + (i % 4) * 400 for i in range(n)],
        width_m=[5 + i % 3 for i in range(n)],
        slope=[0.001 + (i % 6) * 0.0002 for i in range(n)],
        manning_n=[0.04] * n,
    )
    if compound:
        graph.section = SimpleNamespace(
            bankfull_depth_m=[1.0] * n,
            top_width_m=[11.0] * n,
            floodplain_width_m=[31.0 if i % 2 else 11.0 for i in range(n)],
            floodplain_n=[0.07] * n,
        )
    return graph


def _accelerate(channel):
    pytest.importorskip("cuda.bindings")
    channel.prepare_cuda(torch.device("cuda", torch.cuda.current_device()))
    return channel


@pytest.mark.parametrize("compound", [False, True])
@pytest.mark.parametrize("size", [3, 53])
def test_signed_flow_and_gradient_through_hour_boundaries(compound, size):
    network = _network(compound, size)
    cpu = SaintVenant(network)
    gpu = _accelerate(SaintVenant(network))
    rng = torch.Generator().manual_seed(204)
    h = torch.empty_like(cpu.dx).uniform_(0.02, 1.8, generator=rng)
    u = torch.empty_like(h).uniform_(-0.5, 0.5, generator=rng)
    u[cpu.outlet] = 0.12
    # Force initial backflow in both tributaries.
    h[cpu.last[:2]] = 0.22
    h[cpu.neighbour[cpu.last[0]]] = 2.8
    u[cpu.last[:2]] = -0.3
    x = torch.rand((5, size), dtype=torch.double, generator=rng).T
    inputs = [v.requires_grad_() for v in (x, h, u)]
    cpu_out = cpu(x, ChannelState(h, u), seconds=80)
    assert (cpu_out.discharge[:2, 0] < 0).all()
    assert cpu_out.steps > x.size(1)
    expected = (cpu_out.discharge, *cpu_out.state)
    weights = [torch.randn(z.shape, dtype=z.dtype, generator=rng) for z in expected]
    cpu_grad = torch.autograd.grad(expected, inputs, weights)
    for _ in range(2):
        gpu_out = gpu(x, ChannelState(h, u), seconds=80)
        assert cpu_out.steps == gpu_out.steps
        assert gpu_out.residual.abs().max() < 1e-8
        result = (gpu_out.discharge, *gpu_out.state)
        gpu_grad = torch.autograd.grad(result, inputs, weights)
        torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(gpu_grad, cpu_grad, rtol=1e-8, atol=1e-10)


def test_derivative_of_routed_flow_matches_finite_difference_from_rest():
    # Long cells and low inflow keep the 120-second cap active for each step.
    graph = _network()
    graph.length_m = [1000.0] * 3
    channel = _accelerate(SaintVenant(graph, cell_length_m=1000))
    x = torch.full((3, 4), 0.15, dtype=torch.double, requires_grad=True)

    def loss(lateral):
        out = channel(lateral)
        assert out.steps == 120
        return out.discharge[-1].square().sum()

    (grad,) = torch.autograd.grad(loss(x), x)
    delta = torch.zeros_like(x)
    delta[0, 1] = 1e-5
    with torch.no_grad():
        difference = (loss(x + delta) - loss(x - delta)) / 2e-5
    assert grad[0, 1] > 0
    torch.testing.assert_close(grad[0, 1], difference, atol=1e-7, rtol=1e-5)


def test_cuda_restarts_and_clipped_dry_hours_preserve_lateral_gradient():
    network = _network(n=7)
    channel = _accelerate(SaintVenant(network))
    x = torch.zeros((7, 6), dtype=torch.double)
    x[0, 1], x[3, 2] = 3, 2
    x.requires_grad_()
    ref = SaintVenant(network)(x)
    first = channel(x[:, :2])
    next_hour = channel(x[:, 2:], first.state)
    y = torch.cat((first.discharge, next_hour.discharge), dim=1)
    torch.testing.assert_close(y, ref.discharge, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(next_hour.state, ref.state)
    observed = torch.autograd.grad(y.sum(), x)
    expected = torch.autograd.grad(ref.discharge.sum(), x)
    torch.testing.assert_close(observed, expected, rtol=1e-8, atol=1e-10)


def test_cuda_conservation_audit_uses_independent_host_geometry(monkeypatch):
    from neuralngen.distributed import _cuda

    channel = _accelerate(SaintVenant(_network()))
    original = _cuda.integrate_many

    def corrupt_flow(*args):
        result = original(*args)
        result[0][1][0, 0] += 1.0
        return result

    monkeypatch.setattr(_cuda, "integrate_many", corrupt_flow)
    with pytest.raises(FloatingPointError, match="reach 0, interval 0"):
        channel(torch.ones((3, 2)), seconds=60)


@pytest.mark.parametrize("name", ["geometry", "links", "upstream"])
def test_cuda_cannot_replay_a_modified_mesh(name):
    channel = _accelerate(SaintVenant(_network()))
    x = torch.ones((3, 2), dtype=torch.double, requires_grad=True)
    h = torch.full_like(channel.dx, 0.5)
    out = channel(x, ChannelState(h, torch.zeros_like(h)), seconds=2)
    mesh = channel._cuda_mesh
    if name == "geometry":
        mesh.geometry[:, 4] *= 1.1
    else:
        setattr(mesh, name, getattr(mesh, name).clone())
    with pytest.raises(RuntimeError, match="CUDA mesh changed"):
        out.discharge.sum().backward()


def test_cuda_requires_fresh_geometries_and_double_buffers():
    from neuralngen.distributed._cuda import integrate

    channel = _accelerate(SaintVenant(_network()))
    with pytest.raises(ValueError, match="float64"):
        integrate(
            channel._cuda_mesh,
            torch.ones((3, 2), dtype=torch.float32),
            *channel.initial_state(),
            1,
        )
    channel.roughness[0] *= 1.1
    with pytest.raises(RuntimeError, match="geometry changed"):
        channel(torch.ones((3, 2)))
    _accelerate(channel)
    channel.courant = 0.25
    with pytest.raises(ValueError, match="standard hydraulic constants"):
        channel(torch.ones((3, 2)))


def test_cuda_parallel_meshes_match_solo_and_skip_missing_objective():
    from neuralngen.distributed.routing import route_cuda_group

    channels = [
        _accelerate(SaintVenant(_network(i != 1, n))) for i, n in enumerate((3, 4, 53))
    ]
    rng = torch.Generator().manual_seed(952)
    inputs = [
        torch.rand(
            (c.n_reaches, 3), dtype=torch.double, generator=rng, requires_grad=True
        )
        for c in channels
    ]

    # Leave the central basin unsupervised, as in an observational gap.
    def gradients(outputs):
        loss = outputs[0].discharge.sum() + outputs[2].discharge[-1].square().sum()
        return torch.autograd.grad(loss, inputs, allow_unused=True)

    solo = [c(x, seconds=180) for c, x in zip(channels, inputs)]
    baseline = gradients(solo)
    for capacity in (None, 250_000):
        if capacity is not None:
            # Exercise the serial replay with the same forward grouping.
            channels[0]._cuda_mesh.total_memory = capacity
        joint = route_cuda_group(channels, inputs, [None] * 3, seconds=180)
        torch.testing.assert_close(joint, solo, rtol=0, atol=0)
        grad = gradients(joint)
        assert grad[1] is None
        torch.testing.assert_close(grad, baseline, rtol=0, atol=0)


def test_cuda_drag_matches_reference_on_both_sides_of_bankfull():
    # Paired independent reaches with and without a floodplain stay at their
    # initial depth over one step. At bankfull the overbank area is zero,
    # but its clamped derivative still contributes to the velocity gradient.
    graph = _network(n=6)
    graph.downstream = [-1] * 6
    graph.length_m = [500.0] * 6
    cpu = SaintVenant(graph)
    gpu = _accelerate(SaintVenant(graph))
    h = torch.tensor([0.25, 0.25, 1.0, 1.0, 1.25, 1.25], dtype=torch.double)
    x = torch.zeros((6, 1), dtype=torch.double, requires_grad=True)
    h.requires_grad_()

    def response(router):
        out = router(x, ChannelState(h, torch.zeros_like(h)), seconds=1.0)
        assert out.steps == 1
        torch.testing.assert_close(out.state.depth, h, rtol=0, atol=0)
        grad = torch.autograd.grad(out.state.velocity.sum(), (h, x))
        return out.state.velocity, *grad

    torch.testing.assert_close(response(gpu), response(cpu), rtol=1e-10, atol=1e-14)
