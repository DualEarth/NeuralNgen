import numpy as np


def nse(y_true, y_pred):
    """Single-target NSE. Undefined for constant observations or invalid predictions."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Expected matching one-dimensional series")
    valid = np.isfinite(y)
    y, p = y[valid], p[valid]
    if len(y) < 2 or np.ptp(y) == 0 or not np.isfinite(p).all():
        return np.nan
    denominator = np.square(y - y.mean()).sum()
    return 1 - np.square(y - p).sum() / denominator if denominator > 0 else np.nan
