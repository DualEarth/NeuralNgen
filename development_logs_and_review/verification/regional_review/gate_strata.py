"""Stratify blocked derivatives by observed outlet flow within each gauge."""

import itertools

import numpy as np
import pandas as pd
from gate_summary import HERE, emit, ratio, read, table


def record(g):
    zero = g.zero == 1
    clipped = g.multiplier < 1
    return {
        "cases": len(g),
        "zero": zero.sum(),
        "zero_pct": 100 * zero.mean(),
        "zero_depth_pct": ratio(g.loc[zero, "depth"].sum(), g.depth.sum()),
        "positive_hours": g.wet_hours.sum(),
        "weak_hours_pct": ratio(g.wet_weak.sum(), g.wet_hours.sum()),
        "weak_depth_pct": ratio(g.wet_weak_depth.sum(), g.depth.sum()),
        "clipped_pct": 100 * clipped.mean(),
        "mean_multiplier": g.multiplier.mean(),
        "loss_weighted_multiplier": (g.loss * g.multiplier).sum() / g.loss.sum()
        if g.loss.sum() > 0
        else np.nan,
    }


def stratify(raw):
    ref = raw[(raw.path == "frozen") & (raw.draw == 0)]
    assert len(ref) == 3790
    ref = ref[ref.valid >= 84].copy()
    rate = ref.depth / ref.valid
    ref["group"] = 0
    edges = []
    for station, obs in ref[rate > 0].groupby("gauge"):
        local = rate.loc[obs.index]
        knots = local.quantile([0.25, 0.5, 0.75]).to_numpy()
        assert np.all(np.diff(knots) >= 0)
        ref.loc[obs.index, "group"] = 1 + np.searchsorted(knots, local)
        edges.append(
            {
                "gauge": station,
                "positive": len(local),
                "q25": knots[0],
                "q50": knots[1],
                "q75": knots[2],
            }
        )
    panel = raw.merge(
        ref[["gauge", "week", "group", "depth"]],
        on=["gauge", "week"],
        validate="many_to_one",
        suffixes=("", "_ref"),
    )
    assert (panel.valid >= 84).all()
    np.testing.assert_allclose(panel.depth, panel.depth_ref, atol=1e-12, rtol=1e-10)
    assert len(panel) == len(raw[raw.valid >= 84])
    return panel, pd.DataFrame(edges)


def results(modes):
    ar = read([HERE / "frozen_14_weekly.csv.gz"])
    w = read([HERE / "vector_week.csv.gz"])
    ar = ar.merge(
        w[["week", "draw", "clip_value"]], on=["week", "draw"], validate="many_to_one"
    ).rename(columns={"clip_value": "multiplier"})
    frames = [ar]
    for mode in modes:
        epochs = [1] if mode == "cap5" else [1, 2]
        names = [
            f"{mode}_{s}_{t}" for s, t in itertools.product([101, 902, 2026], epochs)
        ]
        steps = read([HERE / f"{name}_steps.csv.gz" for name in names])
        observations = read([HERE / f"{name}_weekly.csv.gz" for name in names])
        keys = ["pass_count", "seed", "week"]
        steps["multiplier"] = np.minimum(
            1, (5 if mode == "cap5" else 1) / (steps.grad_norm + 1e-6)
        )
        frames.append(
            observations.merge(
                steps[keys + ["multiplier"]], on=keys, validate="many_to_one"
            )
        )
    cases, boundaries = stratify(pd.concat(frames, ignore_index=True))
    keys = ["path", "pass_count", "draw", "group"]
    overall = table(cases, keys, record)
    details = table(cases, keys + ["gauge"], record)
    return overall, details, boundaries


if __name__ == "__main__":
    pooled, station, edges = results(("base", "cap5"))
    emit("flow_strata", pooled)
    emit("flow_gauges", station)
    emit("flow_boundaries", edges)
    print(pooled.round(5).to_string(index=False))
