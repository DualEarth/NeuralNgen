"""Compare source event-hour update signs using identical routed residuals.

The central difference of the *squared* objective equals the midpoint residual
times the finite-difference response, up to the constant 2/N. No linearity of
the hydraulic forward pass is assumed. Missing observations are masked.
"""

import csv

import numpy as np
from events import HERE, OUT, ROOT, SOURCE, sources
from response import case


def read_tangent(g, divide, rate="0.1"):
    with np.load(ROOT / f"runs/regional_v11/tangents/{rate}/{g}.npz") as d:
        np.testing.assert_array_equal(d["divide"], divide)
        grad = np.maximum(0.0, d["grad"].astype(np.float64))
    assert grad.shape == (len(divide), 336) and np.isfinite(grad).all()
    total = grad.sum(axis=1, keepdims=True)
    assert np.all(total > 0)
    return (grad / total)[:, :120]


def residuals(g, level, percent):
    with np.load(case(g, level, percent)) as d:
        i = int(d["index"])
        assert 744 <= i < i + 120 <= 24816
        with np.load(ROOT / f"runs/regional_v11/e3/{g}_local.npz") as src:
            assert src["digest"] == d["digest"]
            obs = src["observed"][i : i + 120]
            utc = src["time"][i : i + 120]
        assert str(utc[0])[:19] == d["utc"]
        valid = np.isfinite(obs)
        plus, minus = d["plus_m3s"], d["minus_m3s"]
        mid = 0.5 * (plus + minus)
        residual = np.where(valid, mid - obs, 0)
        taps = d["taps"]
        delta = 2 * d["local_m3s"][0] * percent / 100
        finite = (
            (plus[valid] - obs[valid]) ** 2 - (minus[valid] - obs[valid]) ** 2
        ).sum() / (2 * delta)
        np.testing.assert_allclose(residual @ taps, finite, rtol=1e-8, atol=1e-8)
        return {
            "residual": mid - obs,
            "valid": valid,
            "routed_midpoint": mid,
            "observed": obs,
            "time": utc,
            "input_delta": delta,
            "hydraulic": taps,
            "weights": d["weights"],
            "divide": d["divide"],
            "index": i,
        }


def summarize(g, level, percent, kernel):
    values = residuals(g, level, percent)
    np.savez(OUT / f"direction_{g}_{level}_{percent}.npz", **values)
    valid, taps = values["valid"], values["hydraulic"]
    residual = np.where(valid, values["residual"], 0)
    tangent = values["weights"] @ read_tangent(g, values["divide"])
    methods = {
        "hydraulic": taps,
        "direct": np.eye(1, 120).ravel(),
        "v10": np.pad(kernel, (0, 72)),
        "tangent01": tangent,
    }
    shared = {
        "gauge": g,
        "level": level,
        "percent": percent,
        "index": values["index"],
        "utc": str(values["time"][0])[:19],
    }
    row = {
        **shared,
        "valid": int(valid.sum()),
        "rms_residual": float(np.sqrt((residual[valid] ** 2).mean()))
        if valid.any()
        else None,
    }
    for name, response in methods.items():
        row[name] = float(response @ residual) if valid.any() else None
        row[f"{name}_visible_mass"] = float(response[valid].sum())
        row[f"{name}_l1_difference"] = float(np.abs(response - taps).sum())
    raw = {
        **shared,
        **{f"r_{i}": val if valid[i] else None for i, val in enumerate(residual)},
    }
    return row, raw


if __name__ == "__main__":
    with (SOURCE / "travel_time.csv").open() as fh:
        kernels = {
            r["gauge"]: np.array([float(r[f"lag_{j}"]) for j in range(48)])
            for r in csv.DictReader(fh)
        }
    rows, raw = [], []
    for g in sources():
        for level in ("peak", "typical"):
            row, r = summarize(g, level, 10, kernels[g])
            rows.append(row)
            raw.append(r)
    for name, data in (("directions", rows), ("residuals", raw)):
        with (HERE / f"{name}.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)
