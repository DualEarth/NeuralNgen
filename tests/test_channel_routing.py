"""Physical invariants and sensitivity tests independent of the LSTM."""

from types import SimpleNamespace

import pytest
import torch

from neuralngen.distributed.routing import ChannelState, SaintVenant


def line(n=1, slope=0.001):
    return SimpleNamespace(
        downstream=tuple(range(1, n)) + (-1,),
        length_m=[1000.0] * n,
        width_m=[8.0] * n,
        slope=[slope] * n,
        manning_n=[0.035] * n,
    )


def tributaries():
    graph = line(3)
    graph.downstream = (2, 2, -1)
    return SaintVenant(graph, cell_length_m=1000)


def test_dry_start_hourly_volume_at_confluence():
    solver = tributaries()
    inflow = torch.zeros((3, 24), dtype=torch.double)
    inflow[0, 0] = 5
    inflow[1, 1] = 3
    inflow[2, 2] = 1
    out = solver(inflow)
    assert out.steps > 24
    assert out.residual.abs().max() < 1e-8
    assert out.discharge[-1].min() >= 0
    assert out.discharge[-1, 0].item() < 5
    assert out.discharge[-1, 8] > 0
    assert out.state.depth.min() >= 0
    assert out.discharge[-1].sum() * 3600 + solver.storage(out.state) == pytest.approx(
        9 * 3600, abs=1e-7
    )
    # Reach-scoped continuity includes integrated upstream face exchanges.
    transfer = out.discharge.sum(1) * 3600
    delivered = inflow.sum(1) * 3600 + solver._incoming(transfer) - transfer
    torch.testing.assert_close(
        out.state.depth * solver.plan, delivered, rtol=0, atol=1e-7
    )


def test_dry_rest_and_initial_state_is_not_mutated():
    solver = tributaries()
    state = solver.initial_state()
    out = solver(torch.zeros((3, 1)), state)
    assert not out.discharge.any()
    assert not out.state.depth.any()
    out = solver(torch.ones((3, 1)), state)
    assert out.discharge.sum() > 0
    assert not state.depth.any() and not state.velocity.any()


def test_backwater_and_reversal():
    solver = SaintVenant(line(2, slope=0.00001), cell_length_m=1000)
    depth = torch.tensor([0.3, 1.0], dtype=torch.double)
    state = ChannelState(depth, torch.zeros_like(depth))
    out = solver(torch.zeros(2, 1), state, seconds=240)
    assert out.discharge[0, 0] < 0
    assert out.state.depth[0] > 0.3
    assert out.residual.abs().max() < 1e-9


def test_balanced_water_surface_on_sloping_bed_with_flat_outlet():
    graph = line(3)
    graph.slope = [0.0001, 0.0001, 0.0]
    solver = SaintVenant(graph, cell_length_m=1000)
    h = torch.tensor([0.2, 0.3, 0.35], dtype=torch.double)
    result = solver(torch.zeros(3, 2), ChannelState(h, torch.zeros_like(h)))
    torch.testing.assert_close(result.state.depth, h, rtol=0, atol=1e-12)
    assert result.state.velocity.abs().amax() < 1e-12


def test_uniform_manning_interior_balance():
    solver = SaintVenant(line(4), cell_length_m=1000)
    h = torch.full((4,), 0.65, dtype=torch.double)
    radius = 8 * 0.65 / (8 + 2 * 0.65)
    u = torch.full_like(h, radius ** (2 / 3) * 0.001**0.5 / 0.035)
    # Interior faces are independent of boundary perturbations on this step.
    depth, speed, q = solver._step(h, u, torch.zeros_like(h), 5.0)
    torch.testing.assert_close(depth[1:], h[1:], rtol=0, atol=1e-12)
    torch.testing.assert_close(speed[1:], u[1:], rtol=0, atol=1e-12)
    torch.testing.assert_close(q, u * h * 8)


def test_multiple_concurrent_reverse_donors_cannot_overdraw_storage():
    solver = tributaries()
    h = torch.tensor([0.0, 0.0, 1.0], dtype=torch.double)
    u = torch.tensor([-8.0, -6.0, 2.0], dtype=torch.double)
    updated, _, flow = solver._step(h, u, torch.zeros_like(h), 200.0)
    assert updated.min() >= 0
    assert updated @ solver.plan + flow[-1] * 200 == pytest.approx(h @ solver.plan)


def test_flow_restart_has_same_state_and_discharge():
    solver = tributaries()
    x = torch.rand(3, 6, dtype=torch.double)
    first = solver(x[:, :3])
    second = solver(x[:, 3:], first.state)
    full = solver(x)
    assert torch.equal(second.discharge, full.discharge[:, 3:])
    assert torch.equal(second.state.depth, full.state.depth)
    assert torch.equal(second.state.velocity, full.state.velocity)


def test_adjoint_recomputation_and_finite_difference():
    # Fixed CFL cap in this low-flow experiment avoids differentiating changes
    # of adaptive step count. The target loss is measured at the outlet only.
    solver = tributaries()
    forcing = torch.full((3, 4), 0.15, dtype=torch.double, requires_grad=True)

    def loss(x, recompute=False):
        return solver(x, recompute=recompute).discharge[-1].square().sum()

    loss(forcing).backward()
    raw = forcing.grad.clone()
    assert (raw[:2, :-1] > 0).all()
    forcing.grad = None
    loss(forcing, True).backward()
    torch.testing.assert_close(forcing.grad, raw)
    eps = 1e-5
    delta = torch.zeros_like(forcing)
    delta[0, 1] = eps
    with torch.no_grad():
        estimate = (loss(forcing + delta) - loss(forcing - delta)) / (2 * eps)
    torch.testing.assert_close(raw[0, 1], estimate, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1.0])
def test_reject_invalid_sources(value):
    with pytest.raises(ValueError):
        SaintVenant(line())(torch.tensor([[value]]))


def test_resting_face_has_correct_linearized_mass_flux():
    solver = SaintVenant(line(2), cell_length_m=1000)
    h = torch.ones(2, dtype=torch.double)
    u = torch.zeros_like(h, requires_grad=True)
    flux = solver._step(h, u, torch.zeros_like(u), 1.0)[-1][0]
    assert torch.autograd.grad(flux, u)[0][0] == pytest.approx(8.0)


def test_short_reach_wetting_is_source_aware():
    graph = line()
    graph.width_m = [4.0]
    graph.length_m = [50.0]
    solver = SaintVenant(graph, cell_length_m=1000)
    coarse = solver(torch.ones(1, 1), seconds=120)
    fine = solver(torch.ones(1, 120), seconds=1)
    assert coarse.steps > 1
    assert coarse.discharge.item() == pytest.approx(
        fine.discharge.mean().item(), rel=0.04
    )
    assert coarse.state.depth.item() == pytest.approx(fine.state.depth.item(), rel=0.02)


def test_wet_dam_break_converges_toward_flat_frictionless_riemann_solution():
    # Left rarefaction and right shock. Match rarefaction invariants to
    # Rankine-Hugoniot jump at the intermediate depth by bisection.
    graph = line(slope=0.0)
    graph.length_m = [4000.0]
    graph.manning_n = [1e-9]
    g = SaintVenant.gravity
    left, right = 2.0, 0.5
    c = (g * left) ** 0.5
    low, high = right, left
    for _ in range(60):
        mid = (low + high) / 2
        velocity = 2 * (c - (g * mid) ** 0.5)
        if velocity > (mid - right) * (0.5 * g * (1 / mid + 1 / right)) ** 0.5:
            low = mid
        else:
            high = mid
    speed = mid * velocity / (mid - right)
    errors = []
    for dx in (40.0, 20.0, 10.0):
        route = SaintVenant(graph, cell_length_m=dx)
        x = (torch.arange(len(route.dx), dtype=torch.double) + 0.5) * dx - 2000
        h = torch.where(x < 0, left, right).double()
        out = route(
            torch.zeros(1, 1), ChannelState(h, torch.zeros_like(x)), seconds=150
        )
        xi = x / 150
        exact = torch.where(
            xi < -c,
            left,
            torch.where(
                xi < velocity - (g * mid) ** 0.5,
                (2 * c - xi) ** 2 / (9 * g),
                torch.where(xi < speed, mid, right),
            ),
        )
        errors.append((out.state.depth - exact).abs().mean().item())
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 0.005


def compound_channel(n=4, slope=0.001):
    graph = line(n, slope)
    graph.section = SimpleNamespace(
        bankfull_depth_m=[1.0] * n,
        top_width_m=[11.0] * n,
        floodplain_width_m=[31.0] * n,
        floodplain_n=[0.07] * n,
    )
    return graph


def test_compound_area_derivative_and_inverse():
    solver = SaintVenant(compound_channel(), cell_length_m=1000)
    h = torch.tensor([0.0, 0.5, 1.0, 1.5], dtype=torch.double, requires_grad=True)
    a = solver.area(h)
    assert a.tolist() == pytest.approx([0.0, 4.375, 9.5, 25.0])
    assert torch.autograd.grad(a.sum(), h)[0].tolist() == pytest.approx(
        [8.0, 9.5, 11.0, 31.0]
    )
    torch.testing.assert_close(solver._depth(a), h)
    for value in (1e-12, 1 - 1e-9, 1 + 1e-9, 100):
        h = torch.full((4,), value, dtype=torch.double)
        torch.testing.assert_close(solver._depth(solver.area(h)), h, atol=0, rtol=1e-14)


@pytest.mark.parametrize("depth", [0.5, 1.0, 1.5])
def test_compound_uniform_manning_equilibrium(depth):
    solver = SaintVenant(compound_channel(), cell_length_m=1000)
    h = torch.full((4,), depth, dtype=torch.double)
    low = min(1.0, depth)
    extra = max(depth - 1.0, 0.0)
    wet_area = low * (8 + 1.5 * low) + 11 * extra
    flood_area = 20 * extra
    radius = wet_area / (8 + 2 * (1 + 1.5**2) ** 0.5 * low)
    flood_radius = flood_area / (20 + 2 * extra)
    k_main = wet_area * radius ** (2 / 3) / 0.035
    k_flood = flood_area * flood_radius ** (2 / 3) / 0.07
    q = (k_main + k_flood) * 0.001**0.5
    u = torch.full_like(h, q / (wet_area + flood_area))
    new, speed, flow = solver._step(h, u, torch.zeros_like(h), 5.0)
    torch.testing.assert_close(new[1:], h[1:], atol=1e-13, rtol=0.0)
    torch.testing.assert_close(speed[1:], u[1:], atol=1e-13, rtol=0.0)
    torch.testing.assert_close(flow, torch.full_like(h, q), atol=1e-13, rtol=0.0)


def test_compound_flood_wave_crosses_both_banks_without_losing_water():
    graph = compound_channel(3)
    graph.downstream = (2, 2, -1)
    solver = SaintVenant(graph, cell_length_m=1000)
    x = torch.zeros((3, 12), dtype=torch.double)
    x[0, 1:4] = 42.0
    x[1, 2:5] = 27.0
    x.requires_grad_()
    high = solver(x[:, :4], recompute=True)
    assert (high.state.depth > 1.0).all()
    low = solver(x[:, 4:], high.state, recompute=True)
    assert (low.state.depth < 1.0).all()
    exported = (high.discharge[-1].sum() + low.discharge[-1].sum()) * 3600
    torch.testing.assert_close(
        exported + solver.storage(low.state), x.sum() * 3600, atol=1e-7, rtol=0.0
    )
    assert max(high.residual.abs().max(), low.residual.abs().max()) < 1e-8
    exported.backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(
        x.grad[:2, 1:3], torch.full_like(x.grad[:2, 1:3], 3600), rtol=0.01, atol=0.0
    )


def test_compound_stationary_surface_spanning_bankfull_transition():
    graph = compound_channel(3)
    graph.slope = [0.0002, 0.0002, 0.0]
    solver = SaintVenant(graph, cell_length_m=1000)
    h = torch.tensor([0.85, 1.05, 1.15], dtype=torch.double)
    state = ChannelState(h, torch.zeros_like(h))
    out = solver(torch.zeros(3, 2), state)
    torch.testing.assert_close(out.state.depth, h, atol=1e-12, rtol=0.0)
    assert out.discharge.abs().max() < 1e-10


def test_reconstructed_flux_is_limited_to_its_reach_and_local_extrema():
    graph = line(2)
    graph.length_m = [2500.0, 500.0]
    solver = SaintVenant(graph)
    h = torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0, 2.0], dtype=torch.double)
    u = torch.ones_like(h)
    _, _, q = solver._step(h, u, torch.zeros_like(h), 50.0)
    # Interior affine sections advance by half a cell times (1-Courant).
    torch.testing.assert_close(
        q / 8.0, torch.tensor([1.0, 2.45, 3.0, 1.55, 1.0, 2.0], dtype=torch.double)
    )
    u = -u
    u[-1] = 0
    _, _, q = solver._step(h, u, torch.zeros_like(h), 50.0)
    torch.testing.assert_close(
        q / 8.0, torch.tensor([-1.55, -3.0, -2.45, -1.0, -2.0, 0.0], dtype=torch.double)
    )


def test_reconstructed_mass_transfer_is_exact_per_reach():
    graph = compound_channel(3)
    graph.length_m = [2560.0, 1500.0, 2000.0]
    graph.downstream = (2, 2, -1)
    solver = SaintVenant(graph)
    f = torch.tensor(
        [[0.0, 18.0, 0.0, 0.0], [1.0, 0.0, 18.0, 0.0], [0.0, 1.0, 1.0, 0.0]],
        dtype=torch.double,
    )
    out = solver(f)
    total = solver.area(out.state.depth) * solver.dx
    storage = torch.zeros(3, dtype=total.dtype).index_add(0, solver.reach, total)
    q = out.discharge.sum(dim=1) * 3600
    input_volume = f.sum(dim=1) * 3600
    input_volume[2] += q[:2].sum()
    torch.testing.assert_close(storage + q, input_volume, atol=1e-7, rtol=0)


def test_compiled_step_handles_scalar_cfl_and_recomputed_gradient(monkeypatch):
    eager = SaintVenant(compound_channel(3))
    solver = SaintVenant(compound_channel(3))
    calls = []

    def compile_step(step, dynamic):
        assert dynamic is False

        def run(h, u, source, dt):
            assert dt.ndim == 0 and dt.dtype == torch.double
            calls.append((torch.is_grad_enabled(), h.requires_grad, u.requires_grad))
            return step(h, u, source, dt)

        return run

    monkeypatch.setattr(torch, "compile", compile_step)
    assert solver.prepare_training()
    calls.clear()
    x = torch.full((3, 2), 6.0, dtype=torch.double, requires_grad=True)
    y = solver(x, recompute=True)
    y.discharge[-1].sum().backward()
    g = x.grad.clone()
    x.grad = None
    original = eager(x, recompute=True)
    original.discharge[-1].sum().backward()
    torch.testing.assert_close(g, x.grad)
    torch.testing.assert_close(y.discharge, original.discharge)
    assert set(calls) == {(False, False, False), (True, True, True)}


@pytest.mark.parametrize("issue", ["unavailable", "changed_values"])
def test_failed_compiler_probe_retains_eager_solver(monkeypatch, issue):
    solver = SaintVenant(line(1))

    def compile_step(step, dynamic):
        if issue == "unavailable":
            raise RuntimeError("no C++ compiler")

        def wrong(*args):
            h, u, q = step(*args)
            return h + 1, u, q

        return wrong

    monkeypatch.setattr(torch, "compile", compile_step)
    assert not solver.prepare_training()
    assert not solver(torch.zeros(1, 2)).discharge.any()


@pytest.mark.parametrize("compound", [False, True])
def test_strong_confluence_contraction_does_not_amplify_near_rest(compound):
    branches = 8 if compound else 2
    graph = line(branches + 1, slope=1e-10)
    graph.downstream = (branches,) * branches + (-1,)
    graph.length_m = [500.0] * (branches + 1)
    if compound:
        graph.width_m = [4.0] * branches + [4.5]
        graph.section = SimpleNamespace(
            bankfull_depth_m=[0.27] * branches + [1.4],
            top_width_m=[7.0] * branches + [5.0],
            floodplain_width_m=[21.0] * branches + [15.0],
            floodplain_n=[0.07] * (branches + 1),
        )
    else:
        graph.width_m = [120.0, 120.0, 8.0]
    solver = SaintVenant(graph)
    level = 0.9 if compound else 1.0
    h = torch.full_like(solver.dx, level)
    h[-1] += 1e-6
    out = solver(
        torch.zeros(branches + 1, 1),
        ChannelState(h, torch.zeros_like(h)),
        seconds=1800.0,
    )
    assert (out.state.depth - level).abs().max() < 2e-6
    assert out.state.velocity.abs().max() < 1e-5
    assert out.residual.abs().max() < 1e-7


def test_free_outlet_retains_tiny_bed_drop():
    graph = line(1, slope=4.754e-42)
    graph.length_m = [115.0]
    solver = SaintVenant(graph)
    h = torch.ones_like(solver.dx)
    _, u, _ = solver._step(h, torch.zeros_like(h), torch.zeros_like(h), 1.0)
    assert u.item() > 0
    assert u.item() == pytest.approx(solver.gravity * graph.slope[0], rel=1e-10, abs=0)


def test_very_small_outfall_discharge_still_has_a_consistent_sensitivity():
    graph = line(1, slope=4.754e-42)
    graph.length_m = [115.0]
    solver = SaintVenant(graph)
    alpha = torch.ones((), dtype=torch.double, requires_grad=True)
    hydro = torch.full((1, 2), 0.001, dtype=torch.double)

    def value(scale):
        return solver(scale * hydro).discharge.sum()

    value(alpha).backward()
    eps = 1e-5
    fd = (value(1 + eps) - value(1 - eps)) / (2 * eps)
    assert fd > 0
    torch.testing.assert_close(alpha.grad, fd, atol=0, rtol=0.01)


def test_single_precision_channel_cannot_silently_degrade_conservation():
    with pytest.raises(TypeError, match="float64"):
        SaintVenant(line()).float()(torch.ones(1, 1))
    solver = SaintVenant(line())
    h = torch.full(solver.dx.shape, 0.1, dtype=torch.float32)
    out = solver(torch.ones(1, 2), ChannelState(h, h))
    assert out.state.depth.dtype == torch.float64
    assert out.residual.abs().max() < 1e-8


def test_reach_ledger_catches_canceling_errors_and_reports_the_reach():
    graph = line(3)
    graph.reach_ids = ("upstream-A", "upstream-B", "outlet")
    graph.downstream = (2, 2, -1)
    solver = SaintVenant(graph, cell_length_m=1000)
    # Equal and opposite source errors conserve the network total.
    solver.fraction[0] -= 0.125
    solver.fraction[1] += 0.125
    with pytest.raises(FloatingPointError, match="upstream-A, interval 0"):
        solver(torch.ones(3, 1), seconds=60)


def test_reach_ledger_uses_signed_confluence_volume_and_custom_duration():
    solver = tributaries()
    h = torch.tensor([0.3, 0.5, 2.0], dtype=torch.double)
    out = solver(torch.zeros((3, 3)), ChannelState(h, torch.zeros_like(h)), seconds=60)
    assert (out.discharge[:2] < 0).any()
    assert out.residual.abs().max() < 1e-8


def test_replay_memory_accounts_for_actual_steps_and_unobserved_networks():
    from neuralngen.distributed._cuda import _serialize_replay

    mesh = SimpleNamespace(total_memory=1_000_000, cells=100)
    # Six steps need seven states, 84,000 bytes.
    assert not _serialize_replay([mesh, mesh], [6, 0])
    assert _serialize_replay([mesh, mesh], [6, 6])
    with pytest.raises(RuntimeError, match="one hour needs"):
        _serialize_replay([mesh], [100])


def test_cold_start_gradient_with_adaptive_step_lengths():
    # Equal step counts need not imply equal dt values. The adjoint freezes
    # the accepted clock. Bound the discrepancy on this shallow outfall.
    graph = line(slope=1e-5)
    graph.width_m = [30.0]
    graph.length_m = [250.0]
    graph.manning_n = [0.04]
    solver = SaintVenant(graph)
    x = torch.tensor([[0.5]], dtype=torch.double, requires_grad=True)
    result = solver(x)
    (grad,) = torch.autograd.grad(result.discharge.sum(), x)
    with torch.no_grad():
        plus, minus = solver(x + 1e-5), solver(x - 1e-5)
        fd = (plus.discharge - minus.discharge) / 2e-5
    assert plus.steps == minus.steps == result.steps == 42
    assert fd.item() == pytest.approx(0.195442, abs=1e-6)
    torch.testing.assert_close(grad, fd, rtol=0.011, atol=0)
