"""Diagnostic CPU build of the finite-volume forward calculation for short panels.

The hydraulic step, CFL acceptance, retries, hourly integration and geometry
come from the application. Serial loops replace cooperative grid operations.
The compiled object exists only in a temporary local build directory.
"""

import ctypes
import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from neuralngen.distributed.routing import SaintVenant

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "src/neuralngen/distributed/_routing.cu"
FIELD_NAMES = (
    "dx",
    "width",
    "distance",
    "drop",
    "roughness",
    "fraction",
    "share",
    "wave_dx",
    "bank",
    "top",
    "bank_area",
    "bank_run",
    "bank_perimeter",
    "full_width",
    "overbank_width",
    "overbank_n",
)


def serial_source():
    text = SOURCE.read_text()
    head = text[text.index("constexpr double g") : text.index("#define TID")]
    scalar = text[text.index("DEVICE double area") : text.index("// Warp reduction")]
    operations = text[text.index("DEVICE void step(") :]
    assert 'extern "C" __global__ void route(' in operations
    return (
        "#include <math.h>\n"
        + head
        + """
#define DEVICE inline
#define __global__
#define FOR_UPSTREAM(k) for (int k = edge.first; k < edge.stop; ++k)
#define FOR_CELLS for (int i = 0; i < mesh.cells; ++i)
#define TID 0
inline void sync_grid() {}
"""
        + scalar
        + """
inline double wave_rate(const Mesh &mesh, const Step *s) {
    double rate = 0.0;
    FOR_CELLS {
        const double h = s[i].h, u = s[i].u;
        const double hj = s[mesh.link[i].next].h;
        const double r = (fabs(u) + sqrt(g*fmax(h,hj))) / mesh.geo[i].wave_dx;
        if (!isfinite(r) || !isfinite(h) || h < 0) return INFINITY;
        rate = fmax(rate, r);
    }
    return rate;
}
"""
        + operations
    )


@lru_cache(maxsize=1)
def kernel():
    with TemporaryDirectory(dir=HERE) as folder:
        lib = Path(folder) / "serial.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fno-math-errno",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            text=True,
            input=serial_source(),
            check=True,
        )
        run = ctypes.CDLL(str(lib)).route
    ix = ctypes.c_int
    real = ctypes.c_double
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    run.argtypes = [
        ix,
        ix,
        ix,
        real,
        real,
        ix,
        f64,
        i32,
        i32,
        f64,
        f64,
        f64,
        i32,
        f64,
    ] + [ctypes.c_void_p] * 5
    run.restype = None
    return run


def structure(channel):
    n = len(channel.dx)
    assert channel.compound
    geo = np.ascontiguousarray(
        np.stack([getattr(channel, key).numpy() for key in FIELD_NAMES], axis=1),
        dtype=np.float64,
    )
    outlet = channel.outlet.numpy()
    neighbor = channel.neighbour.numpy()
    src = np.flatnonzero(~outlet)
    incoming = neighbor[src]
    upstream = np.ascontiguousarray(
        src[np.argsort(incoming, kind="stable")], dtype=np.int32
    )
    end = np.cumsum(np.bincount(incoming, minlength=n))
    last = np.zeros(n, dtype=np.int32)
    last[channel.last.numpy()] = 1
    links = np.ascontiguousarray(
        np.column_stack(
            [
                neighbor,
                channel.previous.numpy(),
                channel.reach.numpy(),
                np.r_[0, end[:-1]],
                end,
                channel.internal.numpy(),
                last,
            ]
        ),
        dtype=np.int32,
    )
    assert geo.shape == (n, 16) and links.shape == (n, 7)
    assert np.isfinite(geo).all() and len(upstream) == end[-1]
    assert 0 <= links.min() and links.max() <= n and last.sum() == channel.n_reaches
    assert np.all(links[:, :2] < n) and np.all(links[:, 2] < channel.n_reaches)
    return geo, links, upstream


@torch.no_grad()
def route(network, depth, check=False, *, proposal_factor=1.0, observe_faces=None):
    """Nonlinear routing from cold start. Returns depth and closure statistics."""
    channel = SaintVenant(network, proposal_factor=proposal_factor)
    cells, sites = len(channel.dx), channel.n_reaches
    assert (
        depth.ndim == 2
        and depth.shape[0] == sites
        and np.isfinite(depth).all()
        and depth.min() >= 0
    )
    geo, links, upstream = structure(channel)
    factor = np.asarray(network.area_km2, dtype=float) / 3.6
    tape = np.zeros((2 * cells, 15), dtype=np.float64)
    state = np.zeros((2, cells))
    result = []
    max_error = max_steps = 0
    run = kernel()
    for start in range(0, depth.shape[1], 1008):
        x = np.ascontiguousarray(
            depth[:, start : start + 1008].T * factor[None], dtype=np.float64
        )
        q = np.zeros_like(x)
        count = len(q)
        states = np.zeros((count + 1, 2, cells))
        states[0] = state
        steps = np.zeros(count, dtype=np.int32)
        run(
            cells,
            sites,
            count,
            3600.0,
            channel.proposal_factor,
            0,
            geo,
            links,
            upstream,
            x,
            states,
            q,
            steps,
            tape,
            None,
            None,
            None,
            None,
            None,
        )
        assert steps.min() > 0 and np.isfinite(q).all() and np.isfinite(states).all()
        max_steps = max(max_steps, int(steps.max()))
        if start == 0 and check:
            m = min(count, 8)
            reference = channel(torch.from_numpy(x[:m].T)).discharge.numpy().T
            np.testing.assert_allclose(q[:m], reference, rtol=1.0e-9, atol=2.0e-11)
        state = states[-1].copy()
        if observe_faces is not None:
            # Full-network discharges in m³/s. Retain downstream backwater.
            observe_faces(q)
        flow = q[:, channel.terminal.numpy()].sum(1)
        result.append(flow)
        storage = (
            (channel.area(torch.from_numpy(states[:, 0])) * channel.dx).sum(1).numpy()
        )
        residual = (x.sum(1) - flow) * 3600.0 - np.diff(storage)
        max_error = max(max_error, float(np.max(np.abs(residual))))
        assert np.all(
            np.abs(residual) <= 1e-6 + 1e-10 * np.maximum(flow, x.sum(1)) * 3600.0
        )
    return np.concatenate(result) / factor.sum(), {
        "proposal_factor": channel.proposal_factor,
        "max_balance_m3": max_error,
        "max_hour_steps": max_steps,
        "solver_hash": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    }
