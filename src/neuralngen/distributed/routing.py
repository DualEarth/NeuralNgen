"""Differentiable one-dimensional Saint-Venant approximation for river networks.

Local runoff enters with zero streamwise momentum. Each cell owns one face
pointing toward its downstream neighbour. The first downstream cell provides
junction storage, and its stage feeds back into each tributary. A terminal
face has zero depth gradient and no external inflow. See the development
journal for equations, tests and scope of the momentum closure.
"""

from __future__ import annotations

import logging
import math
from numbers import Real
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

# A small margin prevents repeated end-of-step rejections on rising waves.
# The default of 1.0 retains the exact clock of archived training runs.
TRAINING_CFL_FACTOR = 0.995


class ChannelState(NamedTuple):
    depth: Tensor  # m at cell centres
    velocity: Tensor  # m/s at downstream faces, signed internally

    def detach(self):
        return ChannelState(self.depth.detach(), self.velocity.detach())


class Routed(NamedTuple):
    discharge: Tensor  # [reach,time] interval-mean m3/s
    state: ChannelState
    residual: Tensor  # [time] network water balance error, m3
    steps: int


class SaintVenant(nn.Module):
    """Explicit mass transport, upwind momentum, implicit quadratic friction.

    Grid spacing is a numerical resolution for convergence studies. The
    operational recipe uses cells no longer than 500 m and a 0.4 Courant target.
    Network reaches must be ordered upstream first. The network geometry and
    solver buffers use float64, independent of the local neural net precision.
    Where bankfull dimensions are known, use a trapezoidal channel and two
    rectangular overbanks. Without these dimensions the section is rectangular.
    """

    gravity = 9.80665
    courant = 0.4
    dry_depth = 1e-9

    def __init__(
        self, network, *, cell_length_m: float = 500.0, proposal_factor: float = 1.0
    ):
        super().__init__()
        if (
            isinstance(proposal_factor, bool)
            or not isinstance(proposal_factor, Real)
            or not 0 < proposal_factor <= 1
        ):
            raise ValueError("CFL proposal factor must be in (0, 1]")
        self._proposal_factor = float(proposal_factor)
        if not math.isfinite(cell_length_m) or cell_length_m <= 0:
            raise ValueError("Cell length must be finite and positive")
        self._compiled_step = None
        self._cuda_mesh = None
        self.n_reaches = len(network.downstream)
        if not self.n_reaches:
            raise ValueError("Empty network")
        for i, j in enumerate(network.downstream):
            if j != -1 and not i < j < self.n_reaches:
                raise ValueError("Expected downstream index after its source or -1")

        def geometry(values, allow_zero=False):
            x = torch.as_tensor(values, dtype=torch.float64)
            if x.shape != (self.n_reaches,) or not torch.isfinite(x).all():
                raise ValueError("Invalid channel geometry")
            if (x < 0).any() or (not allow_zero and (x == 0).any()):
                raise ValueError("Invalid nonpositive channel geometry")
            return x

        self.ids = tuple(getattr(network, "reach_ids", range(self.n_reaches)))
        # Check integrated fluxes against the input topology independently
        # of the solver's cell-to-cell neighbour indices.
        receiver = torch.tensor(network.downstream, dtype=torch.long)
        self.register_buffer("terminal", receiver == -1, persistent=False)
        self.register_buffer("receiver", receiver.clamp_min(0), persistent=False)
        lengths = geometry(network.length_m)
        count = torch.ceil(lengths / cell_length_m).long().clamp_min(1)
        last = count.cumsum(0) - 1
        first = last - count + 1
        reach = torch.arange(self.n_reaches).repeat_interleave(count)
        neighbour = torch.arange(len(reach)) + 1
        for i, j in enumerate(network.downstream):
            neighbour[last[i]] = first[j] if j >= 0 else last[i]
        outlet = neighbour == torch.arange(len(reach))
        dx = (lengths / count)[reach]
        slope = geometry(network.slope, allow_zero=True)[reach]
        width = geometry(network.width_m)[reach]
        # Relative bed drops suffice for a dendritic network. Ghost bed at an
        # outlet continues the terminal bed slope.
        fall = 0.5 * (dx * slope + (dx * slope)[neighbour])
        for name, value in {
            "reach": reach,
            "neighbour": neighbour,
            "last": last,
            "outlet": outlet,
            "dx": dx,
            "distance": 0.5 * (dx + dx[neighbour]),
            "drop": fall,
            "width": width,
            "plan": width * dx,
            "roughness": geometry(network.manning_n)[reach],
            "fraction": count[reach].double().reciprocal(),
        }.items():
            self.register_buffer(name, value)

        section = getattr(network, "section", None)
        self.compound = section is not None
        if self.compound:
            bank = geometry(section.bankfull_depth_m)[reach]
            top = geometry(section.top_width_m)[reach]
            full = geometry(section.floodplain_width_m)[reach]
            if (top <= width).any() or (full < top).any():
                raise ValueError("Invalid bankfull or compound channel width")
            # Derive horizontal bank run per unit rise from measured dimensions.
            # ChSlp alone has incompatible conventions across routing products.
            z = (top - width) / (2 * bank)
            for name, value in {
                "bank": bank,
                "top": top,
                "bank_area": 0.5 * (top + width) * bank,
                "bank_run": z,
                "bank_perimeter": 2 * torch.sqrt(1 + z.square()),
                "full_width": full,
                "overbank_width": full - top,
                "overbank_n": geometry(section.floodplain_n)[reach],
            }.items():
                self.register_buffer(name, value)

        self.register_buffer("internal", (reach == reach[neighbour]) & ~outlet)
        self.register_buffer(
            "previous", torch.maximum(torch.arange(len(reach)) - 1, first[reach])
        )
        # A downstream half-cell belongs to the faces that enter it.
        # Width fractions partition that storage without duplicating a junction.
        incoming_width = self._incoming(width)
        share = (width / incoming_width[neighbour].clamp_min(1e-24)).masked_fill(
            outlet, 0
        )
        self.register_buffer("share", share)
        self.register_buffer("head", incoming_width == 0)
        # A local face CFL misses the coupled gravity wave when many wide
        # tributaries enter a narrow cell. Bound the linearized row sum by
        # the widest incoming sections and the narrowest receiver. With
        # C=0.4 this gives dt*omega <= 1.6 for the gravity-wave mode.
        incoming_limit = (
            self._incoming(self.full_width) if self.compound else incoming_width
        )
        contraction = ((1 + incoming_limit / width) / 8).clamp_min(1).sqrt()
        effective_dx = torch.minimum(dx, dx[neighbour]) / torch.maximum(
            contraction, contraction[neighbour]
        )
        self.register_buffer("wave_dx", effective_dx)

    @property
    def proposal_factor(self) -> float:
        """Read-only so checkpoint recomputation uses the original proposal."""
        return self._proposal_factor

    def initial_state(self):
        return ChannelState(torch.zeros_like(self.dx), torch.zeros_like(self.dx))

    def area(self, depth):
        """Wetted flow area in m², continuous through bank overtopping."""
        if not self.compound:
            return self.width * depth
        return torch.where(
            depth <= self.bank,
            depth * (self.width + self.bank_run * depth),
            self.bank_area + (depth - self.bank) * self.full_width,
        )

    def _depth(self, area):
        if not self.compound:
            return area / self.width
        # Use a rationalized quadratic root even for nearly vertical banks.
        root = torch.sqrt(self.width.square() + 4 * self.bank_run * area)
        return torch.where(
            area <= self.bank_area,
            2 * area / (self.width + root),
            self.bank + (area - self.bank_area) / self.full_width,
        )

    def _drag(self, depth):
        """Return the factor in S_f = factor * u |u| for depth-mean u."""
        floor = self.dry_depth
        if not self.compound:
            radius = self.width * depth / (self.width + 2 * depth)
            return self.roughness.square() / radius.clamp_min(floor).pow(4 / 3)

        # Parallel Manning conveyances share the same friction slope.
        # The artificial vertical interface between subsections is not bed.
        below = torch.minimum(depth, self.bank)
        above = (depth - self.bank).clamp_min(0)
        main = below * (self.width + self.bank_run * below) + self.top * above
        perimeter = self.width + self.bank_perimeter * below
        perimeter = perimeter + torch.where(self.overbank_width == 0, 2 * above, 0.0)
        flood = self.overbank_width * above
        flood_perimeter = self.overbank_width + 2 * above
        rm = (main / perimeter).clamp_min(floor)
        rf = (flood / flood_perimeter.clamp_min(floor)).clamp_min(floor)
        conveyance = (
            main * rm.pow(2 / 3) / self.roughness
            + flood * rf.pow(2 / 3) / self.overbank_n
        )
        return ((main + flood) / conveyance.clamp_min(1e-24)).square()

    def storage(self, state):
        return (self.area(state.depth) * self.dx).sum()

    def _volumes(self, depth):
        """Cell volumes and per-reach storage for an independent continuity check."""
        volumes = self.area(depth) * self.dx
        with torch.no_grad():
            by_reach = self.dx.new_zeros(self.n_reaches).index_add_(
                0, self.reach, volumes.detach()
            )
        return volumes.sum(), by_reach

    @torch.no_grad()
    def _check_balance(self, storage, discharge, lateral, errors, seconds):
        """Check each reach and UTC interval before returning or advancing state.

        Independent signed reach-end volumes should account for each reach's
        storage change. An error on one tributary cannot cancel another.
        Allow 1 cm³ absolute roundoff plus 1e-10 of the transported volume.
        """
        exported = discharge * seconds
        incoming = torch.zeros_like(exported).index_add_(
            0, self.receiver, exported.masked_fill(self.terminal[:, None], 0.0)
        )
        source = lateral * seconds
        local = storage.diff(dim=1) + exported - incoming - source
        allowance = 1e-6 + 1e-10 * (exported.abs() + incoming.abs() + source)
        bad = ~torch.isfinite(local) | (local.abs() > allowance)
        if bad.any():
            reach, hour = bad.nonzero()[0].tolist()
            raise FloatingPointError(
                f"Channel volume imbalance at reach {self.ids[reach]}, interval {hour}: "
                f"{local[reach, hour].item():.6g} m³"
            )
        global_limit = 1e-6 + 1e-10 * exported.abs().amax(dim=0)
        if (errors.abs() > global_limit).any():
            hour = int((errors.abs() - global_limit).argmax())
            raise FloatingPointError(
                f"Network volume imbalance at interval {hour}: {errors[hour].item():.6g} m³"
            )

    def _incoming(self, flow):
        # Internal faces only. An outlet's neighbour index is a safe sentinel.
        return torch.zeros_like(flow).index_add(
            0, self.neighbour, flow.masked_fill(self.outlet, 0)
        )

    def _step(self, h, u, source, dt):
        j = self.neighbour
        g = self.gravity
        area = self.area(h)
        volume = area * self.dx
        # Limit the extrapolation of wetted area by the harmonic mean of
        # adjacent differences. Set the slope to zero at extrema and reach
        # boundaries. The fractional correction uses the donor Courant number.
        # This reduces excessive peak damping on long homogeneous reaches.
        dl = area - area[self.previous]
        dr = (area[j] - area).masked_fill(~self.internal, 0.0)
        product = dl * dr
        denom = (dl + dr).masked_fill(product <= 0.0, 1.0)
        half = (product / denom).masked_fill(product <= 0.0, 0.0)
        fraction = (1 - u.abs() * dt / self.dx).clamp_min(0.0)
        left = area + fraction * half
        right = self.area(h[j]) - fraction * half[j].masked_fill(~self.internal, 0.0)
        forward = 0.5 * (u.abs() + u) * left
        reverse = 0.5 * (u.abs() - u) * right
        # A positive face velocity drains its own cell. Negative velocities
        # drain the downstream neighbour, possibly through several tributaries.
        drain = forward + self._incoming(reverse)
        factor = (volume / (dt * drain).clamp_min(1e-24)).clamp_max(1)
        forward = forward * factor
        reverse = reverse * factor[j]
        flux = forward - reverse
        arriving = self._incoming(forward) + reverse + source
        leaving = forward + self._incoming(reverse)
        updated = (volume - dt * leaving).clamp_min(0) + dt * arriving
        depth = self._depth(updated / self.dx)

        # Fluxes on the staggered momentum volumes. For a uniform channel
        # each dual boundary receives the mean of adjacent mass fluxes.
        # At confluences sum the SAME signed fluxes used for tributaries.
        rate = self._incoming(flux)
        right = flux + 0.5 * self.share * (flux[j] - rate[j])
        pos = (right.abs() + right) * 0.5
        neg = (right.abs() - right) * 0.5
        supply = 0.5 * (source + self.share * source[j])
        headwater = torch.where(self.head, 0.5 * forward, 0.0)
        incoming = self._incoming(pos) + neg + supply + headwater
        momentum = self._incoming(pos * u) + neg * u[j]
        # Upwind conservative momentum mixing in velocity form. The clamp
        # prevents dry or strongly unequal cells from using negative weights.
        dual_rate = 0.5 * (updated + self.share * updated[j]) / dt
        advected = u + (momentum - incoming * u) / torch.maximum(
            dual_rate, incoming
        ).clamp_min(1e-24)
        # Subtract depths first. At a free outlet the two depths are
        # identical and adding the drop first can erase a tiny bed slope.
        # Mask the ghost difference in reverse mode as well. Otherwise
        # cancellation of two equal adjoints can bury a much smaller signal.
        surface_drop = self.drop + (depth - depth[j]).masked_fill(self.outlet, 0)
        tentative = advected + dt * g * surface_drop / self.distance
        tentative = torch.where(self.outlet, tentative.clamp_min(0), tentative)
        donor = torch.where(tentative >= 0, depth, depth[j])
        # Stable quadratic root of v + dt*g*S_f(v) = tentative.
        drag = dt * g * self._drag(donor)
        speed = 2 * tentative / (1 + torch.sqrt(1 + 4 * drag * tentative.abs()))
        speed = speed.masked_fill(donor <= self.dry_depth, 0)
        return depth, speed, flux

    @torch.no_grad()
    def _rate(self, h, u):
        # The hydraulic depth A/T cannot exceed h in an expanding section.
        # Use h as a conservative bound through the bankfull transition.
        waves = torch.sqrt(self.gravity * h)
        rate = (
            ((u.abs() + torch.maximum(waves, waves[self.neighbour])) / self.wave_dx)
            .amax()
            .item()
        )
        if not math.isfinite(rate):
            raise FloatingPointError("Nonfinite channel state")
        return rate

    def prepare_cuda(self, device):
        """Check a GPU solve and its runoff gradient against this reference."""
        from ._cuda import CudaMesh, integrate

        if self.dx.device.type != "cpu" or self.dx.dtype != torch.double:
            raise TypeError("Prepare CUDA routing with float64 CPU geometry")
        self._cuda_mesh = None
        self._compiled_step = None
        mesh = CudaMesh(self, device)
        with torch.enable_grad():
            x = self.dx.new_full((self.n_reaches, 2), 0.02, requires_grad=True)
            h = torch.full_like(self.dx, 0.5)
            u = torch.full_like(self.dx, 0.1)
            seconds = 2.0
            ref = self(x, ChannelState(h, u), seconds=seconds)
            states, q, steps = integrate(mesh, x, h, u, seconds)
            if steps != ref.steps:
                raise RuntimeError("CUDA hydraulic preflight disagrees on time steps")

            def probe(flow, depth, velocity):
                loss = flow.sum() + depth.sum() + velocity.sum()
                return flow, depth, velocity, torch.autograd.grad(loss, x)[0]

            torch.testing.assert_close(
                probe(q, *states[-1]),
                probe(ref.discharge, *ref.state),
                atol=1e-10,
                rtol=1e-8,
            )
        self._cuda_mesh = mesh

    def _audit_cuda(self, x, seconds, states, q, steps):
        # Independent reference geometry and topology audit every reach-hour.
        volumes = self.area(states[:, 0]) * self.dx
        with torch.no_grad():
            history = x.new_zeros((self.n_reaches, x.shape[1] + 1))
            history.index_add_(0, self.reach, volumes.T)
        errors = (
            volumes.sum(1).diff()
            + q[self.terminal].sum(0) * seconds
            - x.sum(0) * seconds
        )
        if not torch.isfinite(errors).all() or not torch.isfinite(states[-1, 1]).all():
            raise FloatingPointError("Nonfinite CUDA hydraulic result")
        self._check_balance(history, q, x, errors, seconds)
        # Carry only the terminal cell states across the window boundary.
        return Routed(q, ChannelState(*states[-1].clone()), errors, steps)

    def prepare_training(self):
        """Optimize the same CPU step after checking its outputs and gradient.

        Compilation is a speed optimization for repeated steps on one fixed
        mesh. Do not change PyTorch's global compiler, precision, or thread
        settings. Environments without a usable compiler keep the eager step.
        """
        if self._cuda_mesh is not None:
            return False
        if self._compiled_step is not None:
            return True
        if self.dx.device.type != "cpu" or not hasattr(torch, "compile"):
            return False
        # A scalar tensor argument keeps every accepted CFL value from
        # specializing a new Python float and recompiling a whole graph.
        dt = self.dx.new_tensor(1.0)
        args = [torch.full_like(self.dx, x) for x in (0.5, 0.1, 0.02)]

        def probe(step):
            with torch.no_grad():
                result = step(*args, dt)
            live = [x.detach().requires_grad_() for x in args]
            loss = sum(x.sum() for x in step(*live, dt))
            return (*result, *torch.autograd.grad(loss, live))

        reference = probe(self._step)
        try:
            compiled = torch.compile(self._step, dynamic=False)
            for actual, expected in zip(probe(compiled), reference):
                torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
        except (RuntimeError, AssertionError, OSError, ImportError) as exc:
            # Restrict fallback to this isolated preflight. An exception in
            # actual simulation or training must still stop the run.
            logging.getLogger(__name__).warning(
                "Hydraulic CPU compilation unavailable (%s). Using eager execution.",
                exc,
            )
            return False
        self._compiled_step = compiled
        return True

    def _interval(self, h, u, lateral, seconds):
        source = lateral[self.reach] * self.fraction
        step = self._compiled_step
        if step is not None:
            # One signature for the forward pass and one for its adjoint.
            # New leaves on a detached boundary cannot link adjacent windows.
            if not torch.is_grad_enabled():
                h, u, source = h.detach(), u.detach(), source.detach()
            elif source.requires_grad:
                if not h.requires_grad:
                    h = h.detach().requires_grad_()
                if not u.requires_grad:
                    u = u.detach().requires_grad_()
        elapsed = 0.0
        transport = torch.zeros_like(lateral)
        steps = 0
        rate = self._rate(h, u)
        # Only the initial guess changes. Both accepted-state bounds and the
        # retry rule retain the same hard Courant limit.
        target = self.proposal_factor * self.courant
        while elapsed < seconds:
            # Bound both ends of a step. Dry channels initially have zero
            # wave speed but a large lateral source can fill them rapidly.
            limit = min(120.0, seconds - elapsed)
            dt = min(limit, target / max(rate, 1e-12))
            for _ in range(24):
                if dt <= 0 or steps >= 100000:
                    raise RuntimeError(
                        "CFL step exhausted; inspect channel geometry and inflow"
                    )
                if step is None:
                    hn, un, flux = self._step(h, u, source, dt)
                else:
                    hn, un, flux = step(h, u, source, self.dx.new_tensor(dt))
                next_rate = self._rate(hn, un)
                if next_rate * dt <= self.courant * (1 + 1e-10):
                    break
                dt = 0.95 * self.courant / next_rate
            else:
                raise RuntimeError("Cannot satisfy end-of-step Courant bound")
            h, u, rate = hn, un, next_rate
            transport = transport + dt * flux[self.last]
            elapsed += dt
            steps += 1
        return h, u, transport, steps

    def _inputs(self, lateral_m3s, state, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid forcing interval")
        if self.dx.dtype != torch.double:
            raise TypeError(
                "Channel geometry requires float64. Cast only the local network."
            )
        if lateral_m3s.is_complex():
            raise ValueError("Expected real lateral discharge")
        x = lateral_m3s.to(self.dx)
        if x.ndim != 2 or x.size(0) != self.n_reaches or not x.size(1):
            raise ValueError("Expected [reach,time] lateral discharge")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("Lateral discharge must be finite and nonnegative")
        h, u = state if state is not None else self.initial_state()
        for a in (h, u):
            if (
                a.shape != self.dx.shape
                or a.device != self.dx.device
                or a.is_complex()
                or not torch.isfinite(a).all()
            ):
                raise ValueError("Invalid routing state")
        if (h < 0).any() or (u[self.outlet] < 0).any():
            raise ValueError("Invalid depth or terminal inflow")
        return x, h.to(self.dx), u.to(self.dx)

    def forward(
        self,
        lateral_m3s: Tensor,
        state: ChannelState | None = None,
        *,
        seconds: float = 3600.0,
        recompute: bool = False,
    ) -> Routed:
        """Route piecewise-constant, nonnegative [reach,time] lateral discharge."""
        if self._cuda_mesh is not None:
            return route_cuda_group((self,), (lateral_m3s,), (state,), seconds)[0]
        x, h, u = self._inputs(lateral_m3s, state, seconds)
        before, initial = self._volumes(h)
        history = [initial]
        result = []
        residuals = []
        total_steps = 0
        for lateral in x.unbind(dim=1):
            if (
                recompute
                and torch.is_grad_enabled()
                and any(x.requires_grad for x in (h, u, lateral))
            ):
                # Preserve only the inter-hour boundary states. The deterministic
                # CFL loop is replayed in reverse mode by loss.backward().
                h, u, transport, steps = checkpoint(
                    self._interval,
                    h,
                    u,
                    lateral,
                    seconds,
                    use_reentrant=True,
                    preserve_rng_state=False,
                )
            else:
                h, u, transport, steps = self._interval(h, u, lateral, seconds)
            after, storage = self._volumes(h)
            history.append(storage)
            residuals.append(
                after
                - before
                + transport[self.terminal].sum()
                - seconds * lateral.sum()
            )
            result.append(transport / seconds)
            before = after
            total_steps += steps
        outputs = torch.stack(result, dim=1)
        errors = torch.stack(residuals)
        if (
            not torch.isfinite(errors).all()
            or not torch.isfinite(u).all()
            or not torch.isfinite(outputs).all()
        ):
            raise FloatingPointError("Nonfinite hydraulic result")
        self._check_balance(torch.stack(history, dim=1), outputs, x, errors, seconds)
        return Routed(outputs, ChannelState(h, u), errors, total_steps)


def route_cuda_group(channels, lateral, states, seconds=3600.0):
    """Independently validate every mesh before dispatch and audit every result."""
    from ._cuda import integrate_many

    if len(channels) != len(lateral) or len(channels) != len(states):
        raise ValueError("Each CUDA network needs lateral discharge and a state")
    meshes = []
    inputs = []
    for channel, x, state in zip(channels, lateral, states):
        mesh = channel._cuda_mesh
        mesh.check_geometry(channel)
        meshes.append(mesh)
        inputs.append(channel._inputs(x, state, seconds))
    results = integrate_many(tuple(meshes), inputs, seconds)
    return [
        channel._audit_cuda(x, seconds, *result)
        for channel, (x, _, _), result in zip(channels, inputs, results)
    ]
