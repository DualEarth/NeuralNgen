"""Summarize held-weight and moving-weight credit separately."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "credit"


def read(paths):
    records = [pd.read_csv(p, dtype={"gauge": str, "divide": str}) for p in paths]
    return pd.concat(records, ignore_index=True)


def ratio(x, n):
    return 100 * x / n if n > 0 else np.nan


def emit(name, frame):
    frame.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g")


def gauge_metrics(g):
    labels = len(g)
    positive = g.depth > 0
    zero = g.zero == 1
    prior_only = (g.no_current_credit == 1) & ~zero
    lost = positive & zero
    weak = g.l1_passed <= 1e-12
    assert (g.wet_weak == g.wet_closed + g.wet_weak_route).all()
    assert (g.wet_closed <= g.wet_zero_flow).all()
    assert (g.l1_before >= g.l1_passed - 1e-10).all()
    assert (g.l1_passed >= g.l1_now - 1e-10).all()
    assert (g.closed <= g.zero).all()
    assert (g.wet_hours > 0).equals(positive)
    fallback = g.get("weight_witness", pd.Series(0, index=g.index)).fillna(0) > 0
    assert not ((g.head_bias == 0) & ~zero & g.norm.isna() & ~fallback).any()
    row = {
        "observed": labels,
        "weight_witness": int(fallback.sum()),
        "positive": positive.sum(),
        "positive_hours": g.wet_hours.sum(),
        "observed_depth_mm": g.depth.sum(),
        "loss": g.loss.sum(),
        "dry_current": g.silent.sum(),
        "closed_all": g.closed.sum(),
        "zero": zero.sum(),
        "zero_pct": ratio(zero.sum(), labels),
        "zero_positive": lost.sum(),
        "zero_positive_pct": ratio(lost.sum(), positive.sum()),
        "zero_positive_hours": g.loc[lost, "wet_hours"].sum(),
        "zero_positive_hours_pct": ratio(
            g.loc[lost, "wet_hours"].sum(), g.wet_hours.sum()
        ),
        "zero_depth_mm": g.loc[lost, "depth"].sum(),
        "zero_depth_pct": ratio(g.loc[lost, "depth"].sum(), g.depth.sum()),
        "zero_loss_pct": ratio(g.loc[zero, "loss"].sum(), g.loss.sum()),
        "zero_wet_loss_pct": ratio(
            g.loc[lost, "loss"].sum(), g.loc[positive, "loss"].sum()
        ),
        "zero_closed_positive": (lost & (g.closed == 1)).sum(),
        "zero_clamp_positive": (lost & (g.zero_before_clamp == 0)).sum(),
        "zero_upstream_positive": (
            lost & (g.zero_before_clamp == 1) & (g.exact_residual == 0)
        ).sum(),
        "zero_perfect_positive": (lost & (g.exact_residual == 1)).sum(),
        "zero_perfect": (zero & (g.exact_residual == 1)).sum(),
        "weak_signed_positive": (positive & weak).sum(),
        "weak_signed_positive_pct": ratio((positive & weak).sum(), positive.sum()),
        "prior_only_positive": (positive & prior_only).sum(),
        "silent_with_signal_positive": (positive & ~zero & (g.silent == 1)).sum(),
        "gated_abs_gradient_pct": ratio(
            g.l1_before.sum() - g.l1_passed.sum(), g.l1_before.sum()
        ),
        "prior_abs_gradient_pct": ratio(
            g.l1_passed.sum() - g.l1_now.sum(), g.l1_passed.sum()
        ),
        "access_err_max": g.access_error.max(),
    }
    assert row["zero_positive"] == (
        row["zero_clamp_positive"]
        + row["zero_upstream_positive"]
        + row["zero_perfect_positive"]
    )
    for label in (
        "wet_zero_flow",
        "wet_closed",
        "wet_weak_route",
        "wet_weak_route_dry",
        "wet_prior_only",
        "wet_weak",
    ):
        row[label] = g[label].sum()
        row[label + "_pct"] = ratio(g[label].sum(), g.wet_hours.sum())
    for label in ("wet_closed_depth", "wet_weak_route_depth", "wet_weak_depth"):
        row[label + "_pct"] = ratio(g[label].sum(), g.depth.sum())
    if g.norm.notna().any():
        assert g.norm.notna().all()
        assert (zero == (g.norm == 0)).all()
        weak = ~g.active
        row.update(
            {
                "weak_param": weak.sum(),
                "weak_param_positive": (positive & weak).sum(),
                "weak_param_positive_pct": ratio(
                    (positive & weak).sum(), positive.sum()
                ),
                "weak_param_depth_pct": ratio(
                    g.loc[weak, "depth"].sum(), g.depth.sum()
                ),
                "short_active": ((g.valid < 84) & g.active).sum(),
                "supported": ((g.valid >= 84) & g.active).sum(),
            }
        )
    return row


def local_metrics(g):
    pos = g.positive
    assert len(g) == 116 and g["divide"].nunique() == 116
    assert np.allclose(g.groupby("gauge").area_fraction.sum(), 1)
    assert (g.n_zero_wet <= pos).all() and (g.n_closed_wet <= g.n_zero_wet).all()
    weights = g.area_fraction
    assigned = g.n_zero_wet / pos
    assert np.isfinite(assigned).all()
    return {
        "divides": len(g),
        "positive_divide_weeks": pos.sum(),
        "zero_divide_weeks": g.n_zero_wet.sum(),
        "zero_divide_week_pct": ratio(g.n_zero_wet.sum(), pos.sum()),
        "zero_median_pct": 100 * assigned.median(),
        "zero_max_pct": 100 * assigned.max(),
        "maximum_divide": g.loc[assigned.idxmax(), "divide"],
        "maximum_gauge": g.loc[assigned.idxmax(), "gauge"],
        "closed_divide_pct": ratio(g.n_closed_wet.sum(), pos.sum()),
        "prior_only_divide_pct": ratio(g.n_prior_wet.sum(), pos.sum()),
        "area_weighted_zero_pct": ratio(weights @ g.n_zero_wet, weights @ pos),
        "area_weighted_zero_depth_pct": ratio(
            weights @ g.depth_zero, weights @ g.depth
        ),
        "fully_blocked": (g.n_zero_wet == pos).sum(),
        "never_activated": (g.l1_passed == 0).sum(),
    }


def table(d, keys, func):
    return pd.DataFrame([{**dict(zip(keys, k)), **func(g)} for k, g in d.groupby(keys)])


def summarize(prefix, names, frozen):
    keys = ["pass_count", "draw"] if frozen else ["pass_count", "path", "seed"]
    a = read([HERE / f"{name}_weekly.csv.gz" for name in names])
    b = read([HERE / f"{name}_divides.csv.gz" for name in names])
    assert not a.duplicated(keys + ["gauge", "week"]).any()
    assert not b.duplicated(keys + ["gauge", "divide"]).any()
    assert a.groupby(keys).gauge.nunique().eq(8).all()
    assert a.groupby(keys).valid.sum().nunique() == 1
    assert np.allclose(
        a.groupby(keys).depth.sum(), a.depth.sum() / a.groupby(keys).ngroups
    )
    max_norm = a.groupby(keys + ["week"]).norm.transform("max")
    a["active"] = a.norm > np.maximum(1e-12, 1e-7 * max_norm)
    totals = table(a, keys, gauge_metrics)
    detail = table(a, keys + ["gauge"], gauge_metrics)
    divide = table(b, keys, local_metrics)
    emit(prefix + "_summary", totals)
    emit(prefix + "_gauges", detail)
    emit(prefix + "_local", divide)
    print(prefix, "coverage")
    print(
        totals[
            keys
            + [
                "observed",
                "positive",
                "zero",
                "zero_positive",
                "zero_positive_pct",
                "zero_depth_pct",
                "zero_loss_pct",
                "zero_clamp_positive",
                "zero_closed_positive",
                "wet_closed_pct",
                "wet_weak_route_pct",
                "wet_prior_only_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(prefix, "divides")
    print(divide.round(4).to_string(index=False))
    return totals


def archival(epochs):
    names = [f"frozen_{n}" for n in epochs]
    totals = summarize("frozen", names, True)
    checks = read([HERE / f"{k}_screen.csv" for k in names])
    assert len(checks) == len(names) * 8
    print("max error versus original screening")
    print(checks[["nse_delta", "bias_delta"]].abs().max())
    print(
        totals[totals.draw == 0][
            [
                "pass_count",
                "weak_param",
                "weak_param_positive",
                "weak_param_depth_pct",
                "gated_abs_gradient_pct",
                "weak_signed_positive_pct",
                "access_err_max",
            ]
        ].to_string(index=False)
    )


def scalar_exposure(g):
    # The same clipping scalar applies to all pre-moment gauge derivatives.
    cap = 5.0 if g.path.iloc[0] == "cap5" else 1.0
    c = np.minimum(1, cap / (g.grad_norm + 1e-6))
    masked = c < 1
    nz = g.depth > 0
    return {
        "gauge_weeks": len(g),
        "positive": nz.sum(),
        "clipped_fraction_pct": 100 * masked.mean(),
        "positive_clipped_pct": 100 * masked[nz].mean(),
        "depth_clipped_pct": ratio(g.loc[masked, "depth"].sum(), g.depth.sum()),
        "loss_clipped_pct": ratio(g.loc[masked, "loss"].sum(), g.loss.sum()),
        "mean_multiplier": c.mean(),
        "depth_weighted_multiplier": (g.depth * c).sum() / g.depth.sum(),
        "loss_weighted_multiplier": (g.loss * c).sum() / g.loss.sum(),
        "signed_l1_weighted_multiplier": (g.l1_passed * c).sum() / g.l1_passed.sum(),
    }


def fitting(seeds, passes):
    names = [
        f"{m}_{s}_{e}"
        for m, s, e in itertools.product(("base", "mean"), seeds, range(1, passes + 1))
    ]
    totals = summarize("fit", names, False)
    steps = read([HERE / f"{k}_steps.csv.gz" for k in names])
    keys = ["pass_count", "seed"]
    assert len(steps) == 522 * len(names)
    assert steps.groupby(keys + ["week"]).rng.nunique().eq(1).all()
    assert not steps.duplicated(keys + ["path", "week"]).any()
    observations = read([HERE / f"{n}_weekly.csv.gz" for n in names])
    group = ["path", "pass_count", "seed", "week"]
    paired = observations.merge(
        steps[group + ["grad_norm"]], on=group, validate="many_to_one"
    )
    assert len(paired) == len(observations)
    emit(
        "clip_exposure", table(paired, ["path", "pass_count", "seed"], scalar_exposure)
    )
    emit("clip_gauges", table(paired, ["path", "pass_count", "gauge"], scalar_exposure))
    scores = read([HERE / f"{k}_scores.csv" for k in names])
    assert len(scores) == 16 * len(names)
    perf = (
        scores.assign(abias=scores.bias.abs())
        .groupby(keys + ["path", "period"], as_index=False)
        .agg(
            gauges=("gauge", "size"),
            median_nse=("nse", "median"),
            median_abs_bias=("abias", "median"),
            passed=("passed", "sum"),
            mean_loss=("loss", "mean"),
        )
    )
    assert (perf.gauges == 8).all()
    meta = (
        steps.assign(empty=steps.grad_norm == 0, clipped=steps.grad_norm > 1)
        .groupby(keys + ["path"], as_index=False)
        .agg(
            moving_loss=("loss", "mean"),
            no_gradient=("empty", "sum"),
            clipped=("clipped", "sum"),
            zero_total=("zero", "sum"),
        )
    )
    meta = meta.merge(totals, on=keys + ["path"], validate="one_to_one")
    assert np.array_equal(meta.zero_total, meta.zero)
    assert np.allclose(meta.moving_loss, meta.loss / 522)
    brief = meta[
        keys
        + [
            "path",
            "moving_loss",
            "no_gradient",
            "clipped",
            "zero_total",
            "zero_positive_pct",
            "zero_depth_pct",
            "zero_loss_pct",
            "wet_closed_pct",
        ]
    ]
    emit("fit_epochs", brief)
    emit("fit_scores", perf)
    print("trajectory controls")
    print(brief.round(4).to_string(index=False))
    print("frozen scores")
    print(perf.round(4).to_string(index=False))
    a = scores[scores.path == "base"]
    b = scores[scores.path == "mean"]
    pair = a.merge(
        b,
        on=keys + ["gauge", "period"],
        suffixes=("_base", "_mean"),
        validate="one_to_one",
    )
    assert len(pair) == len(a) == len(b)
    rows = (
        pair.assign(
            dnse=pair.nse_mean - pair.nse_base,
            dbias=pair.bias_mean.abs() - pair.bias_base.abs(),
            better_nse=pair.nse_mean > pair.nse_base,
            better_bias=pair.bias_mean.abs() < pair.bias_base.abs(),
        )
        .groupby(["pass_count", "period"], as_index=False)
        .agg(
            pairs=("gauge", "size"),
            nse_up=("better_nse", "sum"),
            bias_down=("better_bias", "sum"),
            median_nse_change=("dnse", "median"),
            median_abs_bias_change=("dbias", "median"),
            pass_base=("passed_base", "sum"),
            pass_mean=("passed_mean", "sum"),
            loss_base=("loss_base", "mean"),
            loss_mean=("loss_mean", "mean"),
        )
    )
    emit("fit_paired", rows)
    print(rows.round(4).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["frozen", "fit", "all"])
    p.add_argument("--epochs", type=int, nargs="+", default=[3, 7, 10, 14])
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 902, 2026])
    p.add_argument("--passes", type=int, default=2)
    opts = p.parse_args()
    if opts.kind in ("frozen", "all"):
        archival(opts.epochs)
    if opts.kind in ("fit", "all"):
        fitting(opts.seeds, opts.passes)


if __name__ == "__main__":
    main()
