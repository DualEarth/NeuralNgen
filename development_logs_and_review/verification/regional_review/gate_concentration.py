"""Measure how many gauges carry the magnitude of each frozen loss gradient."""

import numpy as np
import pandas as pd
from gate_summary import HERE, emit, read


def clip_share_bounds(g, subset):
    """Bound the effect of global clipping using the known norm of each row.

    One scale c_t applies to all gauge vectors in week t. Let S and M be
    the sum and maximum of their norms. The unknown norm of their vector
    sum lies between max(0, 2 M - S) and S. For a proposed post-clip share
    r the numerator minus r times the denominator is linear in each c_t.
    Minimizing and maximizing it over the allowed scalars bounds the share.
    """
    s = g.groupby("week").norm.sum()
    m = g.groupby("week").norm.max()
    t = subset.groupby("week").norm.sum().reindex(s.index, fill_value=0)
    lower = np.minimum(1, 1 / (s.to_numpy() + 1e-6))
    upper = np.minimum(1, 1 / (np.maximum(2 * m.to_numpy() - s.to_numpy(), 0) + 1e-6))
    assert (upper >= lower - 1e-10).all()

    def root(maximize):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            contrast = t.to_numpy() - mid * s.to_numpy()
            c = np.where((contrast >= 0) == maximize, upper, lower)
            value = contrast @ c
            if value > 0:
                lo = mid
            else:
                hi = mid
        return 50 * (lo + hi)

    return root(False), root(True), int((upper < 1).sum()), int((lower < 1).sum())


def main():
    frames = read([HERE / f"frozen_{i}_weekly.csv.gz" for i in (3, 7, 10, 14)])
    q = frames[frames.draw == 0].copy()
    assert q.norm.notna().all()
    rows = []
    sources = []
    for epoch, z in q.groupby("pass_count"):
        total = z.norm.sum()
        weekly = z.groupby("week").norm
        aggregate = weekly.sum()
        weight = aggregate[aggregate > 0]
        peak = weekly.max().reindex(weight.index) / weight
        ssq = z.assign(square=z.norm**2).groupby("week").square.sum()
        effective = weight**2 / ssq.reindex(weight.index)
        count = weekly.size().reindex(weight.index)
        with_signal = z[z.norm > 0].groupby("week").size().reindex(weight.index)
        assert ((effective <= count + 1e-8) & (effective >= 1 - 1e-8)).all()
        top = z.nlargest(int(np.ceil(0.01 * len(z))), "norm")
        lo, hi, nlo, nhi = clip_share_bounds(z, top)
        rows.append(
            {
                "top_postclip_min_pct": lo,
                "top_postclip_max_pct": hi,
                "clipped_min": nlo,
                "clipped_max": nhi,
                "pass_count": epoch,
                "weeks": len(aggregate),
                "active": len(weight),
                "median_observed": count.median(),
                "median_with_signal": with_signal.median(),
                "n_eff_p25": effective.quantile(0.25),
                "n_eff_median": effective.median(),
                "n_eff_p75": effective.quantile(0.75),
                "largest_median_pct": 100 * peak.median(),
                "dominant": (peak > 0.5).sum(),
                "dominant_fraction_pct": 100 * (peak > 0.5).mean(),
                "top_one_pct_n": len(top),
                "top_one_pct_mass_pct": 100 * top.norm.sum() / total,
            }
        )
        maxs = z.loc[z.groupby("week").norm.idxmax()]
        for g, subset in z.groupby("gauge"):
            low, high, _, _ = clip_share_bounds(z, subset)
            sources.append(
                {
                    "postclip_min_pct": low,
                    "postclip_max_pct": high,
                    "pass_count": epoch,
                    "gauge": g,
                    "weeks": len(subset),
                    "share_grad_pct": 100 * subset.norm.sum() / total,
                    "share_loss_pct": 100 * subset.loss.sum() / z.loss.sum(),
                    "largest_weeks": ((maxs.gauge == g) & (maxs.norm > 0)).sum(),
                    "largest_top_1pct": (top.gauge == g).sum(),
                }
            )
    stats = pd.DataFrame(rows)
    detail = pd.DataFrame(sources)
    np.testing.assert_allclose(detail.groupby("pass_count").share_grad_pct.sum(), 100)
    emit("concentration", stats)
    emit("concentration_gauges", detail)
    print(stats.round(4).to_string(index=False))
    print(detail[detail.pass_count == 14].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
