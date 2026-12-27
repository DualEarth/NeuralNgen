"""Do three independent fits place the same pre-channel water in the same divides?"""

from itertools import combinations

import numpy as np
import pandas as pd
from panels import HERE, OUT, PANELS


def solutions(clock, gauge):
    """Get the frozen equal-budget fields, retaining all WY2012 weather hours."""
    n = 51 if clock == "short" else 14
    with np.load(OUT.parent / f"e3/{gauge}_local.npz") as f:
        order = f["divide"]
        area = f["weights"].astype(float)
    np.testing.assert_allclose(area.sum(), 1)
    assert np.all(area > 0)
    paths = OUT / "hydraulic"
    data = {}
    for seed in [101, 211, 353]:
        name = f"pilot_{clock}_carried_{seed}_{n}"
        with np.load(OUT / name / f"external{n}/{gauge}.npz") as f:
            np.testing.assert_array_equal(order, f["divides"])
            start = int(f["split"])
            field = f["local"][:, start:].astype(float)
            assert field.shape == (len(order), 8784) and np.min(field) >= 0
        with np.load(paths / f"{name}_{n}/{gauge}_0.npz") as f:
            out = f["q"][start:]
        data[seed] = field, out
    return data, area


def pair(area, a, b, u, v):
    """Decompose squared field differences into a basin mean and a spatial part."""
    x, y = area @ a, area @ b
    da = a - x
    db = b - y

    def inner(p, q):
        return area @ (p * q).sum(1)

    def cosine(p, q):
        norm = np.sqrt(inner(p, p) * inner(q, q))
        return inner(p, q) / norm if norm > 0 else np.nan

    def dissimilarity(p, q):
        return 200 * np.abs(p - q).sum() / (p.sum() + q.sum())

    common = np.sum((x - y) ** 2)
    spatial = inner(da - db, da - db)
    total = inner(a - b, a - b)
    np.testing.assert_allclose(common + spatial, total, rtol=1e-10)
    transfer = area @ (np.abs(a - b)).sum(1)
    scale = (x.sum() + y.sum()) / 2
    assert scale > 0 and total > 0
    return {
        "spatial_error_fraction": spatial / total,
        "spatial_cosine": cosine(da, db),
        "annual_spatial_cosine": cosine(
            da.sum(axis=1, keepdims=True), db.sum(axis=1, keepdims=True)
        ),
        "outlet_difference_pct": dissimilarity(u, v),
        "area_mean_difference_pct": dissimilarity(x, y),
        "local_difference_pct": 100 * transfer / scale,
        "opposing_changes_pct": 50 * (transfer - np.abs(x - y).sum()) / scale,
    }


def main():
    rows = []
    source, probe = PANELS["pilot"]
    for gauge in source + probe:
        for clock in ["short", "decade"]:
            data, area = solutions(clock, gauge)
            for left, right in combinations(data, 2):
                a, u = data[left]
                b, v = data[right]
                scores = pair(area, a, b, u, v)
                if len(area) == 1:
                    assert scores["spatial_error_fraction"] < 1e-12
                    scores["spatial_cosine"] = scores["annual_spatial_cosine"] = np.nan
                rows.append(
                    {
                        "period": "future" if gauge in source else "probe",
                        "clock": clock,
                        "gauge": gauge,
                        "divides": len(area),
                        "seed_a": left,
                        "seed_b": right,
                        **scores,
                    }
                )
    d = pd.DataFrame(rows)
    assert len(d) == 72
    d.to_csv(HERE / "stability_pairs.csv", index=False, float_format="%.10g")
    keys = ["period", "clock", "gauge", "divides"]
    per_gauge = d.groupby(keys, as_index=False)[list(scores)].median()
    per_gauge.to_csv(HERE / "stability_gauges.csv", index=False, float_format="%.10g")
    print(per_gauge.groupby(["period", "clock"])[list(scores)].median().round(4).T)
    print(per_gauge[per_gauge.clock == "decade"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
