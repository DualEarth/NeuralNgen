"""Resolve finite-step and conditioning caveats in the CPU pilot."""

import argparse

import numpy as np
import pandas as pd
from diagnose import SCRATCH
from joint_summary import CANDIDATES, PATHS, TOL, emit, pair, read


def dry(g, meta):
    seen = g[g.labels > 0]
    weak = seen[seen.active == 0]
    delta = seen.before - seen.after
    zeros = meta[meta.grad_norm == 0]
    return {
        "observed": len(seen),
        "dry": seen.all_dry.sum(),
        "dry_and_zero_grad": ((seen.all_dry > 0) & (seen.grad_norm == 0)).sum(),
        "wet_and_zero_grad": ((seen.all_dry == 0) & (seen.grad_norm == 0)).sum(),
        "dry_unmoved": ((seen.all_dry > 0) & (seen.changed == 0)).sum(),
        "dry_gains": ((seen.all_dry > 0) & (delta > TOL)).sum(),
        "dry_losses": ((seen.all_dry > 0) & (delta < -TOL)).sum(),
        "weak": len(weak),
        "weak_wet": (weak.all_dry == 0).sum(),
        "weak_unmoved": (weak.changed == 0).sum(),
        "short_active": ((seen.labels < 84) & (seen.active == 1)).sum(),
        "weeks_zero_gradient": len(zeros),
        "momentum_moves": (zeros.delta_norm > 0).sum(),
        "median_momentum_norm": zeros.delta_norm.median(),
    }


def finite(g):
    ok = g[g.supported == 1]
    assert (ok.labels >= 84).all()
    delta = ok.before - ok.after
    pos = ok.predicted_reduction > 0
    good = delta > TOL
    bad = delta < -TOL
    budget = 0.01 * ok.before
    grouped = ok.assign(first=pos, reward=good, loss=bad).groupby(["week", "seed"])
    # The sign of the linearization includes the actual float32 step.
    return {
        "gauge_weeks": len(ok),
        "first_order_gains": pos.sum(),
        "realized_gains": good.sum(),
        "gain_to_loss": (pos & bad).sum(),
        "loss_to_gain": ((~pos) & good).sum(),
        "gains_gt_one_pct": (delta > np.maximum(TOL, budget)).sum(),
        "losses_gt_one_pct": (-delta > np.maximum(TOL, budget)).sum(),
        "weeks": grouped.ngroups,
        "common_first_order": grouped["first"].all().sum(),
        "common_actual": grouped["reward"].all().sum(),
        "opposed_actual": (grouped["reward"].any() & grouped["loss"].any()).sum(),
        "median_cosine": ok.gradient_cosine.median(),
        "min_cosine": ok.gradient_cosine.min(),
    }


def select(g, target):
    raw = "after" if target == "same" else "after_next"
    old = "before" if target == "same" else "before_next"
    lab = "labels" if target == "same" else "following_labels"
    a, p = g[raw + "_adam"], g[raw + "_projected"]
    o = g[old + "_adam"]
    return g.assign(
        adam=a,
        projected=p,
        before=o,
        h_a=np.int64(o - a > TOL),
        h_p=np.int64(o - p > TOL),
        u_a=np.int64(o - a > np.maximum(TOL, 0.01 * o)),
        u_p=np.int64(o - p > np.maximum(TOL, 0.01 * o)),
        w_a=np.int64(a - o > np.maximum(TOL, 0.01 * o)),
        w_p=np.int64(p - o > np.maximum(TOL, 0.01 * o)),
        n=1,
        block=(g.week - 1) // 4 + 1,
    )[g[lab + "_adam"] > 0]


def influence(g, key):
    sums = g.groupby(key)[
        ["adam", "projected", "before", "h_a", "h_p", "u_a", "u_p", "w_a", "w_p", "n"]
    ].sum()
    remaining = sums.sum() - sums
    return sums.assign(
        loss_vs_adam_pct=100 * (sums.projected / sums.adam - 1),
        pre_step_reduction_adam=100 * (1 - sums.adam / sums.before),
        pre_step_reduction_projected=100 * (1 - sums.projected / sums.before),
        wins_change_points=100 * (sums.h_p - sums.h_a) / sums.n,
        gains_1pct_change_points=100 * (sums.u_p - sums.u_a) / sums.n,
        losses_1pct_change_points=100 * (sums.w_p - sums.w_a) / sums.n,
        remainder_loss_vs_adam_pct=100 * (remaining.projected / remaining.adam - 1),
        remainder_win_change_points=100 * (remaining.h_p - remaining.h_a) / remaining.n,
    ).reset_index()


def water(d):
    """Associate dry local gates with aggregate depth and source errors."""
    x = d[(d.method == "adam") & (d.state == "carry") & (d.labels > 0)]
    rows = []
    for gauge in x.gauge.unique():
        with np.load(SCRATCH / f"e3/{gauge}_local.npz") as raw:
            area = float(raw["area"])
            divides = len(raw["divide"])
        with np.load(SCRATCH / f"history/{gauge}.npz") as raw:
            assert str(raw["gauge"]) == gauge
            times = pd.DatetimeIndex(raw["time"])
            i = times.get_loc("2009-01-01 00:00:00")
            y = raw["observed"][i : i + 52 * 168].reshape(52, 168) * 3.6 / area
        for week, block in enumerate(y, 1):
            rows.append(
                {
                    "gauge": gauge,
                    "week": week,
                    "valid": np.isfinite(block).sum(),
                    "depth": np.nansum(block),
                    "divides": divides,
                }
            )
    joined = x.merge(pd.DataFrame(rows), on=["gauge", "week"], validate="many_to_one")
    assert len(joined) == len(x) and (joined.labels == joined.valid).all()
    rows = []
    for (path, seed), g in joined.groupby(["path", "seed"]):
        for kind, inactive in [
            ("dry", g.all_dry == 1),
            ("zero", g.grad_norm == 0),
            ("weak", g.active == 0),
        ]:
            if path == "dropout" and kind != "dry":
                continue
            cols = g[inactive]
            rows.append(
                {
                    "path": path,
                    "seed": seed,
                    "group": kind,
                    "n": len(g),
                    "included": len(cols),
                    "positive": (cols.depth > 0).sum(),
                    "above_mm": (cols.depth > 1).sum(),
                    "depth_mm": cols.depth.sum(),
                    "total_mm": g.depth.sum(),
                    "depth_pct": 100 * cols.depth.sum() / g.depth.sum(),
                    "pre_loss": cols.before.sum(),
                    "total_loss": g.before.sum(),
                    "error_pct": 100 * cols.before.sum() / g.before.sum(),
                    "silent_divide_weeks": cols.dead.sum(),
                    "all_divide_weeks": g.divides.sum(),
                }
            )
    emit("water", pd.DataFrame(rows), True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 902, 2026])
    args = p.parse_args()
    d = read("gauge", PATHS, args.seeds)
    z = read("weeks", PATHS, args.seeds)
    water(d)
    d = d[(d.state == "carry") & d.path.isin(CANDIDATES) & d.method.isin(CANDIDATES)]
    assert len(d) == len(args.seeds) * 52 * 8 * 4
    details, finite_rows = [], []
    for (path, method), g in d.groupby(["path", "method"]):
        first = {"path": path, "method": method}
        meta = z[z.path == path]
        details.append({**first, **dry(g, meta)})
        finite_rows.append({**first, **finite(g)})
    emit("dry", pd.DataFrame(details), True)
    emit("finite", pd.DataFrame(finite_rows), True)
    comparisons, robust, sync = [], [], []
    for path, g in pair(d).groupby("path"):
        for target in ("same", "following"):
            x = select(g, target)
            prefix = {"path": path, "target": target}
            sync.append(
                {
                    **prefix,
                    "observed": len(x),
                    "adam_gain_gt1pct": x.u_a.sum(),
                    "projected_gain_gt1pct": x.u_p.sum(),
                    "adam_worse_gt1pct": x.w_a.sum(),
                    "projected_worse_gt1pct": x.w_p.sum(),
                }
            )
            for name in ("gauge", "block"):
                obs = influence(x, name)
                comparisons.append(
                    obs.rename(columns={name: "id"}).assign(**prefix, kind=name)
                )
                robust.append(
                    {
                        **prefix,
                        "omitted": name,
                        "n": len(obs),
                        "lower_loss": (obs.loss_vs_adam_pct < 0).sum(),
                        "better_hitrate": (obs.wins_change_points > 0).sum(),
                        "min_loss_excl": obs.remainder_loss_vs_adam_pct.min(),
                        "max_loss_excl": obs.remainder_loss_vs_adam_pct.max(),
                        "min_hits_excl": obs.remainder_win_change_points.min(),
                        "max_hits_excl": obs.remainder_win_change_points.max(),
                    }
                )
    emit("influence", pd.concat(comparisons), False)
    emit("omissions", pd.DataFrame(robust), True)
    emit("material", pd.DataFrame(sync), True)


if __name__ == "__main__":
    main()
