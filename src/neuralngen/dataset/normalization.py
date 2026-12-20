import json

import numpy as np


def _area(area):
    if not np.all(np.isfinite(area)) or np.any(np.asarray(area) <= 0):
        raise ValueError("Expected positive finite area in km²")
    return area


def convert_cms_to_mmhr(q_cms, area_km2):
    return q_cms * 3.6 / _area(area_km2)


def runoff_mmhr_to_cms(runoff_mmhr, basin_area_km2):
    return runoff_mmhr * _area(basin_area_km2) / 3.6


def runoff_mmday_to_cms(runoff_mmday, basin_area_km2):
    return runoff_mmday * _area(basin_area_km2) / 86.4


def runoff_mmhr_to_cfs(runoff_mmhr, basin_area_km2):
    return runoff_mmhr_to_cms(runoff_mmhr, basin_area_km2) / 0.028316846592


def compute_scalers(dataframes, variables):
    """Combine population moments without stacking all basins."""
    moments = {v: (0, 0.0, 0.0) for v in variables}
    for df in dataframes:
        for v in variables:
            x = df[v].dropna().to_numpy(dtype=float)
            if not len(x):
                continue
            n, m, s = moments[v]
            delta = x.mean() - m
            total = n + len(x)
            moments[v] = (
                total,
                m + delta * len(x) / total,
                s + x.var() * len(x) + delta**2 * n * len(x) / total,
            )
    stats = {}
    for v, (n, m, s) in moments.items():
        if not n or not np.isfinite([m, s]).all():
            raise ValueError(f"Invalid training data for {v}")
        stats[v] = {"mean": float(m), "std": float(np.sqrt(s / n)) or 1.0}
    return stats


def _transform(df, stats, inverse):
    result = df.copy()
    for v, p in stats.items():
        m, s = p["mean"], p["std"]
        if not np.isfinite([m, s]).all() or s < 0:
            raise ValueError(f"Invalid scaler for {v}")
        s = s or 1.0
        result[v] = df[v] * s + m if inverse else (df[v] - m) / s
    return result


def apply_scalers(df, scalers):
    return _transform(df, scalers, False)


def inverse_scale(scaled_df, scalers):
    return _transform(scaled_df, scalers, True)


def save_scalers(scalers, filepath):
    with open(filepath, "w") as f:
        json.dump(scalers, f, indent=2, allow_nan=False)


def load_scalers(filepath):
    with open(filepath) as f:
        return json.load(f)
