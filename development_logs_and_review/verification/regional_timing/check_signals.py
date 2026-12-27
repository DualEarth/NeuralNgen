"""Deterministic controls for offset sign, masks, shape and peak attenuation."""

import numpy as np
from signals import describe, lag, match_peaks, relative_shape

x = np.zeros(5000)
for j in (300, 1200, 2300, 3700, 4500):
    x[j - 5 : j + 6] = np.r_[np.arange(1, 7), np.arange(5, 0, -1)]
y = np.roll(x, 6) * 0.6
mask = x.copy()
mask[822:1300] = np.nan
for z in (x, mask):
    stats, events = describe(z, y, match_peaks(z))
    assert stats["flow_whole_h"] == stats["peak_lag_h"] == 6
    assert (
        abs(stats["flow_lag_h"] - 6) < 1.0e-3
        and abs(stats["centroid_lag_h"] - 6) < 1.0e-9
    )
    assert abs(stats["peak_ratio"] - 0.6) < 1.0e-9
    assert abs(stats["concentration_ratio"] - 1.0) < 1.0e-9
    assert len(events) == (4 if z is mask else 5)
assert lag(y, x)[0] == -6
assert np.isnan(lag(x, np.ones_like(x))[1])
assert abs(relative_shape(x, y, y * 2 + 1)[0] - 1) < 1.0e-9
assert abs(relative_shape(x, y, x * 2 + 1)[0]) < 1.0e-9
assert np.isnan(relative_shape(x, x, y)[0])
print("Timing controls passed")
