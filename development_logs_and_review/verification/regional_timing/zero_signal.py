"""Construct volume-preserving changes invisible to every projected outlet hour.

All weights and transport kernels come from the eight development sources.
Admissibility in a single depth layer ensures the incremental map is linear.
"""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from measure import transfer
from scipy.ndimage import minimum_filter1d
from serial_channel import route
from timing_data import END, HERE, WARM, checksum, read

from neuralngen.distributed.travel import HORIZON, TravelProjection

SHAPE = np.sin(np.pi * (np.arange(12) + 0.5) / 12) ** 2
WIDTH = HORIZON + len(SHAPE) - 1
TAIL = HORIZON * 2
KNOTS = np.sqrt([0.001, 0.1])
LOW = np.r_[0.0, KNOTS]
HIGH = np.r_[KNOTS, np.inf]


def capacity(q, weights, starts):
    """Guaranteed symmetric depth margin, expressed as basin depth."""
    layer = np.searchsorted(KNOTS, q)
    gap = np.minimum(q - LOW[layer], HIGH[layer] - q)
    changes = np.cumsum(np.diff(layer, axis=1, prepend=layer[:, :1]) != 0, axis=1)
    stable = changes[:, starts] == changes[:, starts + WIDTH - 1]
    limit = minimum_filter1d(gap, size=WIDTH, axis=1)[:, starts + WIDTH // 2]
    return weights[:, None] * limit * stable


def background(c, kind):
    if kind == "smooth":
        start = WARM
        q = np.full((len(c.network), start + WIDTH + TAIL), 0.1)
        q[:, start : start + 96] += (
            0.05 * np.sin(np.pi * (np.arange(96) + 0.5) / 96) ** 2
        )
    else:
        q = c.truth[:, :END].copy()
        starts = np.arange(WARM, END - WIDTH - TAIL + 1)
        admissible = capacity(q, c.weights, starts)
        # Form triples of comparable capacity. Pick one interval per network
        # using only the source runoff margins, before computing any channels.
        objective = np.sort(admissible, axis=0)[::-1][2::3].sum(0)
        assert objective.max() > 0
        start = int(starts[objective.argmax()])
        q = q[:, : start + WIDTH + TAIL]
    caps = capacity(q, c.weights, np.array([start]))[:, 0]
    return q, start, caps


def perturb(c, q, start, limits):
    """Terms telescope in instantaneous volume and after channel convolution."""
    ranking = np.argsort(-limits, kind="stable")
    triples = ranking[: 3 * (np.count_nonzero(limits > 0) // 3)].reshape(-1, 3)
    selection = np.searchsorted(KNOTS, q[:, start])
    delta = np.zeros_like(q)
    control = np.zeros_like(q)
    details = []
    sl = slice(start, start + WIDTH)
    for j, idx in enumerate(triples):
        q0 = q[idx, sl]
        layer = selection[idx]
        np.testing.assert_array_equal(
            np.searchsorted(KNOTS, q0), np.broadcast_to(layer[:, None], q0.shape)
        )
        lo = LOW[layer, None]
        hi = HIGH[layer, None]
        margin = np.minimum(q0 - lo, hi - q0).min(1)
        assert np.all(margin > 0)
        weight = c.weights[idx, None]
        np.testing.assert_allclose(margin * weight[:, 0], limits[idx], atol=1e-15)
        kernels = c.taps[layer, idx]
        assert kernels.shape == (3, HORIZON) and kernels.min() >= 0
        np.testing.assert_allclose(kernels.sum(1), 1.0, rtol=1e-13, atol=1e-15)
        pulse = np.stack([np.convolve(h, SHAPE) for h in kernels])
        z = np.roll(pulse, -1, axis=0) - np.roll(pulse, 1, axis=0)
        scale = 0.8 * limits[idx].min() / np.max(abs(z))
        delta[idx, sl] = scale * z / weight
        # A cyclic permutation preserves per-hour magnitude and area sum,
        # and perturbs the phase cancellation at the original outlets.
        control[idx, sl] = scale * np.roll(z, 1, axis=0) / weight
        for i, l, m in zip(idx, layer, margin):
            details.append(
                {
                    "triple": j,
                    "divide": c.network.divide_ids[i],
                    "active_layer": l,
                    "weight": c.weights[i],
                    "min_depth_margin": m,
                    "multiplier": scale,
                }
            )
    for change in (delta, control):
        for sign in (-1.0, 1.0):
            alt = q + sign * change
            assert alt.min() >= 0
            np.testing.assert_array_equal(
                np.searchsorted(KNOTS, alt), np.searchsorted(KNOTS, q)
            )
        assert np.max(abs(c.direct(change))) < 1e-12
        assert np.max(abs(change.sum(1))) < 1e-12
    np.testing.assert_allclose(c.direct(abs(delta)), c.direct(abs(control)), atol=1e-14)
    return delta, control, details


def projection(c, q, start):
    operator = TravelProjection(
        torch.from_numpy(c.weights[None]), torch.from_numpy(c.taps), 168
    )
    result = []
    for begin in range(start, q.shape[1], 168):
        end = min(begin + 168, q.shape[1])
        partial = torch.from_numpy(q[:, begin + 1 - HORIZON : end])
        result.extend(operator(partial, end - begin)[0].numpy())
    return np.asarray(result)


def hydraulic(c, q, start):
    full, audit = route(c.network, q, proposal_factor=1.0)
    independent = transfer(c, q)
    return {
        "projection": projection(c, q, start),
        "nonlinear": full[start:],
        "mc5": independent[start:],
    }, audit


def compare(c, q, start, change, record, output, flow):
    left = q + change
    right = q - change
    a, first = hydraulic(c, left, start)
    b, second = hydraulic(c, right, start)
    differences = {name: a[name] - b[name] for name in a}
    absolute = c.direct(abs(left - right))[start:]
    spread = np.abs(left - right)[:, start:]
    top = np.unravel_index(np.argmax(spread), spread.shape)
    assert absolute.sum() > 0
    summary = {
        **record,
        "max_local_mm_h": spread.max(),
        "area_mean_abs_peak_mm_h": absolute.max(),
        "mean_moved_mm": 0.5 * absolute.sum(),
        "max_area_sum_error_mm_h": np.max(abs(c.direct(left - right))),
        "max_divide_total_error_mm": np.max(abs((left - right).sum(1))),
        "min_depth_mm_h": float(min(left.min(), right.min())),
        "peak_change_divide": c.network.divide_ids[top[0]],
        "max_balance_m3": max(first["max_balance_m3"], second["max_balance_m3"]),
        "a_hash": checksum(left),
        "b_hash": checksum(right),
    }
    assert summary["max_area_sum_error_mm_h"] < 1e-12
    assert summary["max_divide_total_error_mm"] < 1e-12
    for method, d in differences.items():
        peak = np.max(abs(d))
        absolute_integral = np.sum(abs(d))
        summary[method + "_peak_mm_h"] = peak
        summary[method + "_relative_l1"] = absolute_integral / np.sum(absolute)
        summary[method + "_relative_peak"] = peak / np.max(absolute)
        summary[method + "_signed_mm"] = np.sum(d)
        summary[method + "_tail_abs_mm"] = np.sum(abs(d[-168:]))
        flow.extend(
            {
                **record,
                "solver": method,
                "relative_hour": j,
                "plus": a[method][j],
                "minus": b[method][j],
                "difference": d[j],
            }
            for j in range(96)
        )
    if record["experiment"] == "cancelled":
        assert summary["projection_peak_mm_h"] < 1e-12
    output.append(summary)


def main():
    torch.set_num_threads(1)
    table = []
    membership = []
    traces = []
    profiles = []
    start_clock = monotonic()
    for c in read("replicated"):
        for kind in ("smooth", "teacher"):
            q, start, limits = background(c, kind)
            delta, control, details = perturb(c, q, start, limits)
            meta = {
                "gauge": c.gauge,
                "background": kind,
                "start": start,
                "utc": str(c.utc[start].astype("datetime64[h]"))
                if kind == "teacher"
                else "",
                "active": len(details),
            }
            membership.extend({**meta, **line} for line in details)
            for i, divide in enumerate(c.network.divide_ids):
                if not delta[i].any():
                    continue
                for hour in range(96):
                    t = start + hour
                    profiles.append(
                        {
                            **meta,
                            "divide": divide,
                            "relative_hour": hour,
                            "baseline": q[i, t],
                            "cancelled": delta[i, t],
                            "control": control[i, t],
                        }
                    )
            for label, change in (("cancelled", delta), ("permutation", control)):
                compare(
                    c, q, start, change, {**meta, "experiment": label}, table, traces
                )
            print(
                kind,
                c.gauge,
                len(details),
                round(monotonic() - start_clock, 2),
                flush=True,
            )
    for label, records, compress in (
        ("paired", table, False),
        ("triples", membership, False),
        ("channel", traces, True),
        ("local", profiles, True),
    ):
        name = f"conservative_{label}.csv" + (".gz" if compress else "")
        options = {"method": "gzip", "mtime": 0} if compress else None
        pd.DataFrame(records).to_csv(
            HERE / name, index=False, float_format="%.12g", compression=options
        )
    report = pd.DataFrame(table).groupby(["background", "experiment"])
    cols = [
        "active",
        "max_local_mm_h",
        "area_mean_abs_peak_mm_h",
        "projection_relative_l1",
        "nonlinear_relative_l1",
        "mc5_relative_l1",
    ]
    print(report[cols].median().round(6).to_string())


if __name__ == "__main__":
    main()
