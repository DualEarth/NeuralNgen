"""Compute numerical sensitivity at fixed local runoff, no observed values."""

import csv

import numpy as np
from events import GAUGES, HERE, OPTIONS, OUT


def differences(q, base):
    diff = q - base
    return {
        "relative_l1_pct": 100 * np.abs(diff).sum() / base.sum(),
        "relative_l2_pct": 100 * np.linalg.norm(diff) / np.linalg.norm(base),
        "max_difference_m3s": np.abs(diff).max(),
        "peak_change_pct": 100 * (q.max() / base.max() - 1),
        "peak_shift_h": q.argmax() - base.argmax(),
        "centroid_shift_h": np.arange(len(q)) @ (q / q.sum() - base / base.sum()),
        "volume_change_pct": 100 * diff.sum() / base.sum(),
    }


def summarize(sites, variants, prefix=""):
    rows = []
    hydrographs = []
    for g in sites:
        with np.load(OUT / f"{g}_production.npz") as a:
            local, base, utc = a["local"], a["q"], a["time"]
        hydrograph = [
            {"gauge": g, "utc": str(t)[:19], "lag_h": i - 24, "local_m3s": local[i]}
            for i, t in enumerate(utc)
        ]
        for v in variants:
            path = OUT / f"{g}_{v}.npz"
            with np.load(path) as d:
                np.testing.assert_array_equal(utc, d["time"])
                np.testing.assert_array_equal(local, d["local"])
                q = d["q"]
                dx, interval, cfl = OPTIONS[v]
                result = {
                    "gauge": g,
                    "variant": v,
                    "peak_input_utc": str(utc[24])[:19],
                    "grid_m": dx,
                    "seconds": interval,
                    "target_cfl": cfl,
                    **{k: d[k].item() for k in d if d[k].ndim == 0},
                    "local_peak_m3s": local.max(),
                    "peak_m3s": q.max(),
                    "peak_lag_h": q.argmax() - 24,
                    "centroid_lag_h": np.arange(144)
                    @ (q / q.sum() - local / local.sum()),
                    **differences(q, base),
                }
                rows.append(result)
                for r, val in zip(hydrograph, q):
                    r[v] = val
        hydrographs.extend(hydrograph)
    for name, data in (("events", rows), ("hydrographs", hydrographs)):
        with (HERE / f"{prefix}{name}.csv").open("w") as fh:
            wr = csv.DictWriter(
                fh,
                lineterminator="\n",
                fieldnames=list(dict.fromkeys(k for row in data for k in row)),
            )
            wr.writeheader()
            wr.writerows(data)


if __name__ == "__main__":
    summarize(GAUGES, OPTIONS)
    extra = ("02296500", "03456500", "11451100", "11473900", "09510200", "03439000")
    summarize(extra, ("production", "exchange15", "grid250", "grid125"), "regime_")
