"""Controlled spatial rainfall for the eight synthetic development networks.

The generated rainfall preserves each station's original hourly area mean.
The input case and every observed gauge record stay separate from the
generated studies. A synthetic study starts with no usable observations.
"""

from dataclasses import replace

import numpy as np
import torch
from panels import Arrays


def spatial_rainfall(rain, elevation, areas, contrast=0.8):
    """Generate [divide,hour] rainfall from one [hour] regional series.

    Split the domain into equal-area halves ordered by elevation. Average the
    two rates within the one divide that straddles the area median. At the
    first storm the high half has multiplier 1+contrast. Reverse both
    multipliers after each dry gap of at least 24 consecutive hours.
    """
    rain = np.asarray(rain, dtype=float)
    elevation = np.asarray(elevation, dtype=float)
    areas = np.asarray(areas, dtype=float)
    if (
        rain.ndim != 1
        or not len(rain)
        or np.any(rain < 0.0)
        or elevation.ndim != 1
        or len(elevation) < 2
        or areas.shape != elevation.shape
        or np.any(areas <= 0.0)
        or not 0.0 <= contrast <= 1.0
        or any(not np.isfinite(v).all() for v in (rain, elevation, areas))
    ):
        raise ValueError(
            "Expected one hourly rain series, finite terrain, positive areas and contrast from 0 to 1"
        )
    w = areas / areas.sum()
    ordering = elevation.argsort(kind="stable")
    a = w[ordering]
    lower = np.minimum(a, np.maximum(0.5 - np.cumsum(a) + a, 0.0))
    zone = np.empty_like(a)
    zone[ordering] = 1.0 - 2.0 * lower / a
    assert abs(w @ zone) < 1.0e-12 and abs(zone).max() <= 1.0 + 1.0e-12
    wet = np.flatnonzero(rain > 0.0)
    orientation = np.zeros(len(rain))
    if len(wet):
        count = np.r_[0, np.cumsum(np.diff(wet) > 24)]
        orientation[wet] = np.where(count % 2 == 0, 1, -1)
    values = rain[None] * (1.0 + contrast * zone[:, None] * orientation[None])
    assert values.min() >= 0
    np.testing.assert_allclose(w @ values, rain, atol=1.0e-12, rtol=1.0e-12)
    return values


def spatial_study(study, contrast=0.8, *, validation_only=False):
    """Create a synthetic source. Replace observed with simulated labels before fit.

    The default includes all pre-test hours in a single weather history,
    including the warm-up. A validation-only test starts its alternating storm
    sequence at the validation boundary.
    """
    base = study.domain
    start = study.validation.start if validation_only else 0
    stop = study.validation.stop
    fields = base.forcing.clone()
    shared = base.forcing[:, start:stop, 0]
    if not torch.equal(shared, shared[:1].expand_as(shared)):
        raise ValueError("Expected one shared precipitation series per watershed")
    rain = spatial_rainfall(
        shared[0].numpy(),
        base.attributes[:, 0].numpy(),
        base.network.area_km2,
        contrast,
    )
    fields[:, start:stop, 0] = torch.from_numpy(rain)
    label = (study.camels_source or {}).get("gauge_id", study.gauges[0].location_id)
    return replace(
        study,
        domain=replace(base, forcing=fields),
        observed=torch.full_like(study.observed, torch.nan),
        camels_source={"gauge_id": label, "synthetic_rain_contrast": contrast},
    )


class SpatialArrays(Arrays):
    """Preserve one forcing row per divide in search.draw and search.rollout.

    The original Arrays uses a single station series for all divides in a
    study. This adapter retains the expanded data explicitly. Divide-level
    runoff ratios must use each corresponding local rainfall when reported.
    """

    def __init__(self, studies, kernels, device):
        super().__init__(studies, kernels, device)
        self.weather = torch.cat([s.domain.forcing[:, : self.end] for s in studies]).to(
            device
        )
        self.index = torch.arange(len(self.weather), device=device)
        assert len(self.index) == self.area.shape[1] == len(self.attributes)
