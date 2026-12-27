"""Paired timing statistics. Positive lags mean a prediction arrives late."""

import numpy as np
from scipy.signal import correlate, find_peaks
from timing_data import metrics


def lag(truth, simulation, radius=48):
    """Peak correlation on the exact same reference support for every offset."""
    y = np.asarray(truth, dtype=float)[radius:-radius]
    x = np.asarray(simulation, dtype=float)
    assert x.ndim == 1 and x.size == len(y) + 2 * radius and np.isfinite(x).all()
    valid = np.isfinite(y)
    if valid.sum() < 72 or np.ptp(y[valid]) == 0 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan
    # Center once before sliding over all lags. Recenter each shifted simulation
    # inside the denominator and exclude identical reference gaps in every test.
    yy = np.where(valid, y - y[valid].mean(), 0)
    x = x - x.mean()
    if valid.all():

        def moving_sum(z):
            v = np.r_[0.0, np.cumsum(z)]
            return v[len(y) :] - v[: -len(y)]

        xx = moving_sum(x * x) - moving_sum(x) ** 2 / len(y)
    else:
        mask = valid.astype(float)
        xx = (
            correlate(x * x, mask, mode="valid")
            - correlate(x, mask, mode="valid") ** 2 / valid.sum()
        )
    denominator = np.sqrt(np.maximum(xx, 0) * float(yy @ yy))
    rho = correlate(x, yy, mode="valid")
    np.divide(rho, denominator, where=denominator > 0, out=rho)
    rho[denominator == 0] = -np.inf
    if not np.isfinite(rho).any():
        return np.nan, np.nan, np.nan
    idx = np.flatnonzero(rho == rho.max())
    j = idx[np.argmin(abs(idx - radius))]
    offset = 0.0
    if 0 < j < len(rho) - 1 and np.isfinite(rho[j - 1 : j + 2]).all():
        left, center, right = rho[j - 1 : j + 2]
        delta = 2 * center - left - right
        if delta > 0:
            offset = 0.5 * (right - left) / delta
            assert abs(offset) < 0.5000001
    return int(j - radius), float(j - radius + offset), float(rho[j])


def relative_shape(reference, delayed, simulation):
    """Coefficient along the standardized channel-induced shape change.

    Standardize all three trajectories to zero mean and unit Euclidean norm.
    Remove the part of the delayed template parallel to the direct trajectory.
    This coefficient equals zero on direct and one on delayed, up to scaling.
    """
    z = np.stack((reference, delayed, simulation)).astype(float)
    z = z[:, np.isfinite(z).all(0)]
    z -= z.mean(1, keepdims=True)
    n = np.linalg.norm(z, axis=1)
    if np.min(n) <= 1e-14:
        return np.nan, np.nan, np.nan
    direct, channel, estimate = z / n[:, None]
    direction = channel - (direct @ channel) * direct
    norm = float(direction @ direction)
    if norm < 1e-8:
        return np.nan, np.nan, norm
    return (
        float(estimate @ direction / norm),
        float(estimate @ (channel - direct)),
        norm,
    )


def match_peaks(y, radius=36):
    """Prioritize prominent reference responses, with disjoint complete windows."""
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(y)
    if valid.sum() <= 2 * radius or y[valid].std() == 0:
        return np.empty(0, dtype=int)
    # Detect local maxima within complete runs. Retain the largest prominences
    # among the eligible events. No simulated values enter event selection.
    top = []
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(int)))
    for a, b in edges.reshape(-1, 2):
        if b - a < 2 * radius + 1:
            continue
        peaks, properties = find_peaks(y[a:b], prominence=0.5 * y[valid].std())
        for j, p in zip(peaks + a, properties["prominences"]):
            if (
                a + radius <= j < b - radius
                and y[j] > 0
                and y[j] >= y[j - radius : j + radius + 1].max()
            ):
                top.append((-p, int(j)))
    count = max(1, round(len(y) * 8 / (365 * 24)))
    chosen = []
    for _, j in sorted(top):
        if all(abs(j - i) > 2 * radius for i in chosen):
            chosen.append(j)
            if len(chosen) == count:
                break
    return np.array(sorted(chosen), dtype=int)


def event_details(y, q, indices, radius=36):
    """Timing, amplitude and concentration inside a fixed reference window."""
    delta = np.arange(-radius, radius + 1)
    events = []
    for i in indices:
        ref = np.asarray(y[i + delta], dtype=float)
        pred = np.asarray(q[i + delta], dtype=float)
        assert np.isfinite(ref).all() and np.isfinite(pred).all()
        peak = pred.max()
        true_peak = ref.max()
        assert true_peak == ref[radius] and true_peak > 0 and ref.sum() > 0
        peak_lag = centroid_lag = np.nan
        if np.ptp(pred) > 0 and np.ptp(ref) > 0:
            maxima = delta[pred == peak]
            peak_lag = int(maxima[np.argmin(abs(maxima))])

            def center(v):
                z = v - v.min()
                return float((delta @ z) / z.sum())

            centroid_lag = center(pred) - center(ref)
        events.append(
            {
                "hour": int(i),
                "peak_lag_h": peak_lag,
                "centroid_lag_h": centroid_lag,
                "peak_mm_h": true_peak,
                "sim_peak_mm_h": peak,
                "peak_ratio": peak / true_peak,
                "volume_ratio": pred.sum() / ref.sum(),
                "concentration_ratio": (peak / pred.sum()) / (true_peak / ref.sum())
                if pred.sum() > 0
                else np.nan,
                "edge": int(abs(peak_lag) == radius),
            }
        )
    return events


def describe(y, q, peaks, radius=36):
    out = metrics(y, q)
    for name, ref, p in (("flow", y, q), ("rise", np.diff(y), np.diff(q))):
        whole, h, peak = lag(ref, p)
        out.update(
            {f"{name}_lag_h": h, f"{name}_whole_h": whole, f"{name}_max_r": peak}
        )
    events = event_details(y, q, peaks, radius)
    out["events"] = len(events)
    out["timed"] = sum(np.isfinite(e["peak_lag_h"]) for e in events)
    out["edge_events"] = sum(e["edge"] for e in events)
    for key in (
        "peak_lag_h",
        "centroid_lag_h",
        "peak_ratio",
        "concentration_ratio",
        "volume_ratio",
    ):
        values = [e[key] for e in events if np.isfinite(e[key])]
        out[key] = float(np.median(values)) if values else np.nan
    return out, events
