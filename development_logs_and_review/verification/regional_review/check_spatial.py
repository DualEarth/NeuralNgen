"""Check area preservation, storm boundaries and the training data adapter."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from panels import PANELS, PLAN, panel_case
from search import Trial, draw
from spatial_rain import SpatialArrays, spatial_rainfall, spatial_study
from teacher import rainfall_runoff

HERE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1)
    # Three unequal areas. The middle elevation spans the area median.
    z = [4, 2, 3]
    weights = np.array([0.2, 0.25, 0.55])
    rain = np.zeros(50)
    rain[[0, 24, 49]] = 1
    x = spatial_rainfall(rain, z, weights)
    # Hour 24 follows 23 dry hours, hour 49 follows 24 dry hours.
    np.testing.assert_allclose(x[0, [0, 24, 49]], [1.8, 1.8, 0.2])
    np.testing.assert_allclose(x[1, [0, 24, 49]], [0.2, 0.2, 1.8])
    np.testing.assert_allclose(weights @ x, rain)
    np.testing.assert_allclose(spatial_rainfall(rain * 0, z, weights), 0)
    np.testing.assert_allclose(
        spatial_rainfall(rain, z, weights, 0), np.broadcast_to(rain, x.shape)
    )
    plan = json.loads(PLAN.read_text())
    gauges = PANELS["pilot"][0]
    assert set(gauges) <= plan["train"].keys()
    assert not set(gauges) & plan["holdout"].keys()
    pairs = [panel_case(plan["train"][g], g, "year") for g in gauges]
    sources, taps = zip(*pairs)
    cases = tuple(spatial_study(s) for s in sources)
    a = SpatialArrays(cases, torch.cat(taps, dim=1), "cpu")
    assert not torch.isfinite(a.observed).any()
    fields, _ = draw(a, Trial(), None)
    assert torch.equal(
        fields, torch.cat([s.domain.forcing[:, : a.train.stop] for s in cases])
    )
    assert torch.equal(
        a.weather.index_select(0, a.index),
        torch.cat([s.domain.forcing[:, : a.end] for s in cases]),
    )
    q, et, balance = rainfall_runoff(a.weather.numpy(), a.attributes.numpy())
    i = 0
    rows = []
    for s, b in zip(cases, sources):
        name = s.camels_source["gauge_id"]
        assert b.observed.isfinite().any() and not s.observed.isfinite().any()
        assert torch.equal(s.domain.forcing[:, :, 1], b.domain.forcing[:, :, 1])
        assert torch.equal(s.domain.forcing[:, s.test], b.domain.forcing[:, b.test])
        assert not torch.equal(
            s.domain.forcing[:, s.train], b.domain.forcing[:, b.train]
        )
        n = len(s.domain.network)
        w = np.array(s.domain.network.area_km2)
        w /= w.sum()
        delta = (
            w @ s.domain.forcing[:, : a.end, 0].numpy()
            - b.domain.forcing[0, : a.end, 0].numpy()
        )
        assert np.max(abs(delta)) < 1.0e-10
        for period, cut in (("fit", s.train), ("future", s.validation)):
            y = q[i : i + n, cut]
            zc = y - w @ y
            rows.append(
                {
                    "gauge": name,
                    "period": period,
                    "divides": n,
                    "hours": y.shape[1],
                    "max_rain_error_mm_h": np.max(abs(delta[cut])),
                    "max_store_error_mm": balance,
                    "runoff_mm": float(w @ y.sum(1)),
                    "et_mm": float(w @ et[i : i + n, cut].sum(1)),
                    "spatial_energy_pct": 100 * (w @ (zc**2).mean(1)) / (w @ y.var(1)),
                }
            )
        i += n
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "spatial_rain.csv", index=False, float_format="%.10g")
    print(frame.groupby("period").median(numeric_only=True).to_string())
    print("max rain error", frame.max_rain_error_mm_h.max())


if __name__ == "__main__":
    main()
