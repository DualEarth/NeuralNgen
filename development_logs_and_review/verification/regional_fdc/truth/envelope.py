"""Check local duration envelopes against known synthetic runoff and routed gauges.

CPU-only. Source records come from regional_trials/teacher.py. This check does
not load a network, trained parameters, measured discharge or holdout data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRIALS = HERE.parents[1] / "regional_trials"
WORK = HERE.parents[3] / "runs/regional_v11"
H = 26 * 168
UTC = pd.date_range("2008-12-01", periods=744 + 52 * 168 + H, freq="h")
P = (np.arange(H) + 0.5) / H
TOL = 1e-10


def read(folder, gauge, area):
    root = WORK / "trials" / folder
    with np.load(root / f"{gauge}_teacher.npz") as local:
        q = local["q"]
        ids = local["divide"]
        assert str(local["gauge"]) == gauge
    with np.load(root / f"{gauge}_outlet.npz") as outlet:
        assert str(outlet["gauge"]) == gauge
        np.testing.assert_array_equal(outlet["utc"], UTC.to_numpy())
        r = outlet["q"]
    with np.load(WORK / "e3" / f"{gauge}_local.npz") as geo:
        assert str(geo["gauge"]) == gauge
        np.testing.assert_array_equal(ids, geo["divide"])
        w = geo["weights"]
        total = float(geo["area"])
        assert np.all(w > 0) and abs(w.sum() - 1) < 1e-12
        np.testing.assert_allclose(total * w, area.loc[geo["divide"]], rtol=1e-8)
    assert q.shape == (len(w), len(UTC)) and r.shape == (len(UTC),)
    return q[:, -H:], r[-H:] * (3.6 / total), w


def envelopes(curves, w):
    order = curves.argsort(axis=0, kind="stable")
    ordered = np.take_along_axis(curves, order, axis=0)
    mass = w[order].cumsum(axis=0)
    levels = [(mass >= p).argmax(axis=0) for p in (0.05, 0.95)]
    lo, hi = ordered[levels, np.arange(H)]
    assert np.all((ordered[0] <= lo) & (lo <= hi) & (hi <= ordered[-1]))
    return {"minmax": (ordered[0], ordered[-1]), "area90": (lo, hi)}


def distance(q, lo, hi):
    # Signed distance to the nearest boundary. Inside contributes zero.
    d = q - q.clip(lo, hi)
    d[np.abs(d) <= TOL] = 0
    return d


def compare(key, q, d):
    segments = {
        "all": np.ones(H, bool),
        "highest_1": P < 0.01,
        "highest_5": P < 0.05,
        "middle_90": (P >= 0.05) & (P <= 0.95),
        "lowest_5": P > 0.95,
        "lowest_1": P > 0.99,
    }
    for part, use in segments.items():
        z = np.abs(d[use])
        yield {
            **key,
            "ranks": part,
            "n": use.sum(),
            "below": (d[use] < 0).sum(),
            "above": (d[use] > 0).sum(),
            "outside_pct": 100 * (z > 0).mean(),
            "gap_gt_0.01": (z > 0.01).sum(),
            "gap_gt_5pct": (z > 0.05 * q[use]).sum(),
            "max_gap_mm_h": z.max(),
            "gap_volume_pct": 100 * z.sum() / q[use].sum(),
        }


def main():
    scores, checks, examples = [], [], []
    truth = pd.read_csv(TRIALS / "truth.csv", dtype={"gauge": str})
    assert truth.gauge.nunique() == 8 and truth["divide"].nunique() == len(truth) == 116
    for gauge, info in truth.groupby("gauge"):
        for weather, folder in [
            ("shared", "synthetic"),
            ("variable", "synthetic_spatial"),
        ]:
            row = {"gauge": gauge, "weather": weather}
            x, r, w = read(folder, gauge, info.set_index("divide").area)
            assert np.isfinite(x).all() and np.isfinite(r).all()
            assert x.min() >= 0 and r.min() >= 0
            a = w @ x
            assert not distance(a, x.min(0), x.max(0)).any()
            local = np.sort(x, axis=1)[:, ::-1]
            bands = envelopes(local, w)
            direct, routed = np.sort(a)[::-1], np.sort(r)[::-1]
            aligned = w @ local
            assert not distance(aligned, *bands["minmax"]).any()
            np.testing.assert_allclose(aligned.sum(), direct.sum(), rtol=1e-12)
            # The largest k values of a simultaneous area mean sum to at
            # most the area-weighted sum of local top-k values for every k.
            assert np.max(direct.cumsum() - aligned.cumsum()) <= 1e-9
            hour = UTC[-H:]
            peaks = x.argmax(axis=1)
            for band, bounds in bands.items():
                for kind, q in [("direct", direct), ("routed", routed)]:
                    key = {**row, "band": band, "series": kind}
                    scores.extend(compare(key, q, distance(q, *bounds)))
            low, high = bands["minmax"]
            da = distance(direct, low, high)
            dr = distance(routed, low, high)
            checks.append(
                {
                    **row,
                    "divides": len(w),
                    "earliest_local_peak": hour[peaks.min()],
                    "latest_local_peak": hour[peaks.max()],
                    "direct_peak": hour[a.argmax()],
                    "routed_peak": hour[r.argmax()],
                    "direct_mm": direct.sum(),
                    "routed_mm": routed.sum(),
                    "net_change_pct": 100 * (routed.sum() / direct.sum() - 1),
                    "both_out": ((da != 0) & (dr != 0)).sum(),
                    "only_direct_out": ((da != 0) & (dr == 0)).sum(),
                    "only_routed_out": ((da == 0) & (dr != 0)).sum(),
                    "aligned_vs_direct_l1_pct": 100
                    * abs(aligned - direct).sum()
                    / direct.sum(),
                }
            )
            targets = [0, 0.001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999, 1]
            indices = [int(abs(P - p).argmin()) for p in targets] + [abs(dr).argmax()]
            for i in np.unique(indices):
                examples.append(
                    {
                        **row,
                        "rank": i + 1,
                        "exceedance_pct": 100 * P[i],
                        "min": low[i],
                        "area05": bands["area90"][0][i],
                        "area95": bands["area90"][1][i],
                        "max": high[i],
                        "aligned_mean": aligned[i],
                        "direct": direct[i],
                        "routed": routed[i],
                        "routed_gap": dr[i],
                    }
                )
    df = pd.DataFrame(scores)
    assert len(df) == 384
    totals = (
        df.groupby(["weather", "band", "series", "ranks"])[
            ["n", "below", "above", "gap_gt_0.01", "gap_gt_5pct"]
        ]
        .sum()
        .reset_index()
    )
    totals["outside_pct"] = 100 * (totals.below + totals.above) / totals.n
    for name, data in [
        ("station_ranks", df),
        ("pooled_ranks", totals),
        ("checks", pd.DataFrame(checks)),
        ("examples", pd.DataFrame(examples)),
    ]:
        data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g")
    print(UTC[-H], UTC[-1])
    print(totals.query('band=="minmax"').round(3).to_string(index=False))


if __name__ == "__main__":
    main()
