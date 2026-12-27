"""CUDA execution of the channel solver, imported only during GPU fitting."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

_STEP_VALUES = 15  # Doubles in the CUDA Step struct.


def _check(result):
    status, *values = result
    if status.value:
        raise RuntimeError(f"CUDA routing failed with {status!r}")
    return values[0] if values else None


def _headers():
    """Prefer the matching PyTorch runtime wheel, then the local toolkit."""
    major = torch.version.cuda.split(".")[0]
    for name, folder in (("runtime", "cuda_runtime"), ("cccl", "cuda_cccl")):
        try:
            wheel = distribution(f"nvidia-cuda-{name}-cu{major}")
        except PackageNotFoundError:
            continue
        yield wheel.locate_file(f"nvidia/{folder}/include")
    for home in (
        os.getenv("CUDA_HOME"),
        os.getenv("CUDA_PATH"),
        sys.prefix,
        "/usr/local/cuda",
    ):
        if home:
            yield Path(home) / "include"
            yield Path(home) / "include" / "cccl"


@lru_cache(maxsize=None)
def _kernel(device):
    """Compile once per CUDA context without needing a host compiler."""
    from cuda.bindings import driver, nvrtc

    source = Path(__file__).with_name("_routing.cu").read_bytes()
    major, minor = torch.cuda.get_device_capability(device)
    arch = min(10 * major + minor, max(_check(nvrtc.nvrtcGetSupportedArchs())))
    opts = [
        f"--gpu-architecture=compute_{arch}".encode(),
        b"--fmad=false",
        b"--generate-line-info",
    ]
    opts.extend(f"-I{path}".encode() for path in _headers() if path.is_dir())
    program = _check(nvrtc.nvrtcCreateProgram(source, b"_routing.cu", 0, [], []))
    try:
        result = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
        if result[0].value:
            log = bytes(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.rstrip(b"\0").decode(errors="replace"))
        ptx = bytes(_check(nvrtc.nvrtcGetPTXSize(program)))
        _check(nvrtc.nvrtcGetPTX(program, ptx))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))
    module = _check(driver.cuModuleLoadData(ptx))
    return module, _check(driver.cuModuleGetFunction(module, b"route"))


def _layout(cells, max_blocks):
    """Whole warps and one resident block per participating multiprocessor."""
    threads = 32 if cells <= 32 else 64
    blocks = min((cells + threads - 1) // threads, max_blocks)
    return blocks, threads


class CudaMesh:
    """Immutable cell geometry and ordered reverse edges for upstream gathers."""

    def __init__(self, channel, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("CUDA mesh needs a CUDA device")
        self.device = torch.device(
            "cuda",
            torch.cuda.current_device() if device.index is None else device.index,
        )
        properties = torch.cuda.get_device_properties(self.device)
        self.max_blocks = properties.multi_processor_count
        self.total_memory = properties.total_memory
        self._versions = self._signature(channel)
        self.proposal_factor = channel.proposal_factor
        self.cells = channel.dx.numel()
        self.reaches = channel.n_reaches
        for indices, limit in (
            (channel.neighbour, self.cells),
            (channel.previous, self.cells),
            (channel.reach, self.reaches),
            (channel.last, self.cells),
        ):
            if (
                indices.dtype != torch.long
                or indices.min() < 0
                or indices.max() >= limit
            ):
                raise ValueError("Invalid CUDA channel indices")
        values = [
            channel.dx,
            channel.width,
            channel.distance,
            channel.drop,
            channel.roughness,
            channel.fraction,
            channel.share,
            channel.wave_dx,
        ]
        if channel.compound:
            values.extend(
                [
                    channel.bank,
                    channel.top,
                    channel.bank_area,
                    channel.bank_run,
                    channel.bank_perimeter,
                    channel.full_width,
                    channel.overbank_width,
                    channel.overbank_n,
                ]
            )
        else:
            values.extend([torch.zeros_like(channel.dx)] * 8)
        self.geometry = torch.stack(values, dim=1).to(self.device)
        # Keep the same summation order as the CPU's index_add operation.
        incoming = channel.neighbour[~channel.outlet]
        order = torch.argsort(incoming, stable=True)
        idx = (~channel.outlet).nonzero().flatten()[order]
        counts = torch.bincount(incoming, minlength=self.cells)
        stop = counts.cumsum(0)
        last = torch.zeros_like(channel.outlet)
        last[channel.last] = True
        links = torch.stack(
            [
                channel.neighbour,
                channel.previous,
                channel.reach,
                stop - counts,
                stop,
                channel.internal,
                last,
            ],
            dim=1,
        )
        self.links = links.to(device=self.device, dtype=torch.int32)
        self._edges = idx.numel()
        self.upstream = idx.to(device=self.device, dtype=torch.int32)
        self._device_versions = self._device_signature()
        with torch.cuda.device(self.device):
            self.module, self.kernel = _kernel(self.device)
            self.stream = torch.cuda.Stream(device=self.device)

    @staticmethod
    def _signature(channel):
        constants = (channel.gravity, channel.courant, channel.dry_depth)
        if constants != (9.80665, 0.4, 1e-9):
            raise ValueError("CUDA routing requires the standard hydraulic constants")
        return channel.proposal_factor, tuple(
            (id(t), t._version) for t in channel.buffers()
        )

    def _device_signature(self):
        # The same step count can hide a change in the accepted dt sequence.
        return self.proposal_factor, tuple(
            (id(t), t._version) for t in (self.geometry, self.links, self.upstream)
        )

    def check_geometry(self, channel):
        if self._versions != self._signature(channel):
            raise RuntimeError("Channel geometry changed. Prepare CUDA routing again")

    def _check_buffer(self, value, shape, dtype=torch.double):
        # The CUDA driver gets untyped pointers. A shape or dtype mismatch
        # could let a kernel read or write outside a tensor's storage.
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.device != self.device
            or value.dtype != dtype
            or not value.is_contiguous()
            or value.is_neg()
        ):
            raise ValueError(f"Expected contiguous {dtype} {shape} on {self.device}")

    def launch(self, x, states, q, steps, seconds, capacity=0, dstate=None, dx=None):
        from cuda.bindings import driver

        hours = x.shape[0]
        state_shape = (hours + 1, 2, self.cells)
        if not hours or capacity < 0:
            raise ValueError("Invalid CUDA routing dimensions")
        # Replay must differentiate the same mesh used in forward. A change in
        # roughness can preserve both mass and the number of accepted substeps.
        if self._device_signature() != self._device_versions:
            raise RuntimeError("CUDA mesh changed. Prepare CUDA routing again")
        self._check_buffer(self.geometry, (self.cells, 16))
        self._check_buffer(self.links, (self.cells, 7), torch.int32)
        self._check_buffer(self.upstream, (self._edges,), torch.int32)
        self._check_buffer(x, (hours, self.reaches))
        self._check_buffer(states, state_shape)
        self._check_buffer(q, x.shape)
        self._check_buffer(steps, (hours,), torch.int32)
        if capacity:
            self._check_buffer(dstate, state_shape)
            self._check_buffer(dx, x.shape)
        if max(2 * (hours + 1), capacity + 1) * self.cells >= 2**31:
            raise ValueError("Split the CUDA routing window into shorter intervals")
        tape = x.new_empty((max(2, capacity + 1), self.cells, _STEP_VALUES))
        bar = x.new_empty((self.cells, 17)) if capacity else None
        dts = x.new_empty(capacity) if capacity else None
        blocks, threads = _layout(self.cells, self.max_blocks)
        rates = x.new_empty(blocks)
        buffers = (
            self.geometry,
            self.links,
            self.upstream,
            x,
            states,
            q,
            steps,
            tape,
            bar,
            dts,
            dstate,
            dx,
            rates,
        )
        pointers = tuple(b.data_ptr() if b is not None else 0 for b in buffers)
        args = (
            self.cells,
            self.reaches,
            hours,
            seconds,
            self.proposal_factor,
            capacity,
            *pointers,
        )
        types = (ctypes.c_int,) * 3 + (ctypes.c_double, ctypes.c_double, ctypes.c_int)
        types += (ctypes.c_void_p,) * len(buffers)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            _check(
                driver.cuLaunchCooperativeKernel(
                    self.kernel,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream.cuda_stream,
                    (args, types),
                )
            )
        # The launch has no host sync. Each caller joins the worker stream
        # before reading status or releasing cross-stream input storage.


def _counts(steps):
    counts = steps.tolist()
    for hour, count in enumerate(counts):
        if count < 1:
            problem = {
                -1: "CFL step or replay capacity exhausted",
                -2: "cannot satisfy end-of-step Courant bound",
                -3: "nonfinite channel state",
                -4: "inconsistent CFL replay",
            }.get(count, "incomplete integration")
            raise RuntimeError(f"CUDA routing failed at interval {hour}: {problem}")
    return counts


def _serialize_replay(meshes, capacities):
    # Step counts are known only after forward. Leave room for the LSTM,
    # hourly states, other allocations and the stream-local caching allocator.
    total = meshes[0].total_memory
    tape_bytes = 0
    for mesh, capacity in zip(meshes, capacities):
        if not capacity:
            continue
        size = (capacity + 1) * mesh.cells * _STEP_VALUES * 8
        if size >= total:
            raise RuntimeError(
                f"CUDA replay of one hour needs {size} bytes for {mesh.cells} cells "
                f"and {capacity} substeps. Device capacity is {total} bytes"
            )
        tape_bytes += size
    return tape_bytes > total // 8


def _dispatch(meshes, jobs, *, serial=False):
    """Overlap independent basin solves without coupling their CFL clocks."""
    caller = torch.cuda.current_stream(meshes[0].device)
    workers = []
    try:
        for mesh, job in zip(meshes, jobs):
            if job is None:
                continue
            if serial:
                # On the caller stream the allocator can reuse a previous
                # mesh's tape without waiting for a different stream to drain.
                mesh.launch(*job)
                continue
            worker = mesh.stream
            worker.wait_stream(caller)
            workers.append(worker)
            with torch.cuda.stream(worker):
                mesh.launch(*job)
    finally:
        # Join even if a later launch fails. Jobs and temporary routing
        # tensors must not be recycled while raw pointers are in use.
        for worker in workers:
            caller.wait_stream(worker)
    return [_counts(job[3]) if job else None for job in jobs]


class _Route(torch.autograd.Function):
    """One autograd node for concurrent meshes, with separate tensors per mesh."""

    @staticmethod
    def forward(ctx, meshes, seconds, *inputs):
        jobs = []
        for mesh, x, state in zip(meshes, inputs[::2], inputs[1::2]):
            states = x.new_empty((x.shape[0] + 1, 2, mesh.cells))
            states[0].copy_(state)
            q = torch.zeros_like(x)
            steps = x.new_zeros(x.shape[0], dtype=torch.int32)
            jobs.append((x, states, q, steps, seconds))
        counts = _dispatch(meshes, jobs)
        ctx.meshes = meshes
        ctx.seconds = seconds
        ctx.capacity = [max(values) for values in counts]
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*(v for x, s, _, k, _ in jobs for v in (x, s, k)))
        return tuple(
            item
            for (_, s, q, _, _), values in zip(jobs, counts)
            for item in (s, q, sum(values))
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        saved = ctx.saved_tensors
        jobs = []
        result = [None, None]
        for i, capacity in enumerate(ctx.capacity):
            x, states, steps = saved[3 * i : 3 * i + 3]
            dstate, dq = grads[3 * i : 3 * i + 2]
            if dstate is None and dq is None:
                # Missing labels must advance both states, without a backward solve.
                jobs.append(None)
                result.extend((None, None))
                continue
            dx = torch.empty_like(x)
            ds = (
                torch.zeros_like(states)
                if dstate is None
                else dstate.clone(memory_format=torch.contiguous_format)
            )
            dq = torch.zeros_like(x) if dq is None else dq.contiguous()
            jobs.append((x, states, dq, steps.clone(), ctx.seconds, capacity, ds, dx))
            result.extend((dx, ds[0]))
        active = [cap if job else 0 for cap, job in zip(ctx.capacity, jobs)]
        _dispatch(ctx.meshes, jobs, serial=_serialize_replay(ctx.meshes, active))
        return tuple(result)


def integrate_many(meshes, inputs, seconds):
    """Route a group on one device, returning hour boundaries and signed flows."""
    if not meshes or len(meshes) != len(inputs):
        raise ValueError("Supply one routing input per mesh")
    device = meshes[0].device
    tensors = []
    for mesh, (x, h, u) in zip(meshes, inputs):
        if mesh.device != device:
            raise ValueError("A routing group requires one CUDA device")
        if h.shape != (mesh.cells,) or u.shape != h.shape:
            raise ValueError("Expected one depth and velocity per cell")
        tensors.extend((x.T.to(device).contiguous(), torch.stack((h, u)).to(device)))
    out = _Route.apply(meshes, float(seconds), *tensors)
    return [
        (states.to(x.device), q.T.to(x.device), steps)
        for (x, _, _), states, q, steps in zip(inputs, out[::3], out[1::3], out[2::3])
    ]


def integrate(mesh, lateral, h, u, seconds):
    return integrate_many((mesh,), ((lateral, h, u),), seconds)[0]
