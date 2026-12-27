"""Summarize paired interventions and independently trained short paths."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / "updates"
TOL = 1.0e-12
CANDIDATES = ["adam", "projected"]
PATHS = [*CANDIDATES, "dropout"]


def read(name, paths, seeds):
    tables = []
    for path in paths:
        for seed in seeds:
            file = BASE / f"{path}_{seed}_{name}.csv.gz"
            df = pd.read_csv(file, dtype={"gauge": str})
            assert (df.seed == seed).all() and (df.path == path).all()
            tables.append(df)
    return pd.concat(tables, ignore_index=True)


def counts(group, when):
    suffix = "" if when == "same" else "_next"
    label = "labels" if when == "same" else "following_labels"
    x = group[group[label] > 0].copy()
    before = x["before" + suffix]
    after = x["after" + suffix]
    gain = before - after
    z = x.assign(
        before_loss=before, after_loss=after, improved=gain > TOL, worsened=gain < -TOL
    )
    weekly = z.groupby(["seed", "week"])
    return {
        "target": when,
        "gauge_weeks": len(z),
        "improved": int(z.improved.sum()),
        "worsened": int(z.worsened.sum()),
        "better_pct": 100 * z.improved.mean(),
        "weeks": weekly.ngroups,
        "every_gauge": int(weekly.improved.all().sum()),
        "any_worse": int(weekly.worsened.any().sum()),
        "sum_improved": int(
            (weekly.before_loss.sum() - weekly.after_loss.sum() > TOL).sum()
        ),
        "loss_reduction_pct": 100.0 * (1 - after.sum() / before.sum()),
    }


def summaries(df, key):
    rows = []
    for ids, g in df.groupby(key):
        if len(key) == 1 and not isinstance(ids, tuple):
            ids = (ids,)
        for when in ("same", "following"):
            rows.append({**dict(zip(key, ids)), **counts(g, when)})
    return pd.DataFrame(rows)


def support(df):
    rows = []
    for (seed, path), g in df.groupby(["seed", "path"]):
        # The same recorded entering data precede each candidate.
        x = g[g.method == "adam"]
        observed = x.labels > 0
        low = x.labels.between(1, 83)
        weak = observed & ~x.active.astype(bool)
        current_dry = observed & x.all_dry.astype(bool)
        rows.append(
            {
                "seed": seed,
                "path": path,
                "observed": int(observed.sum()),
                "missing": int((~observed).sum()),
                "short": int(low.sum()),
                "weak": int(weak.sum()),
                "no_gradient": int((observed & (x.grad_norm == 0)).sum()),
                "dry": int(current_dry.sum()),
                "dry_with_signal": int((current_dry & (x.active == 1)).sum()),
                "supported": int(x.supported.sum()),
                "projected": int(
                    (
                        g.method.eq("projected")
                        & (g.supported == 1)
                        & (g.predicted_reduction > 0)
                    ).sum()
                ),
                "adam": int((x.supported.eq(1) & (x.predicted_reduction > 0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def frozen(x):
    return (
        x.assign(abias=x.bias_pct.abs())
        .groupby(["path", "seed", "week", "period"], as_index=False)
        .agg(
            gauges=("gauge", "size"),
            loss=("loss", "mean"),
            nse=("nse", "median"),
            absolute_bias_pct=("abias", "median"),
            passed=("passed", "sum"),
            inactive=("inactive", "sum"),
        )
    )


def pair(g):
    direct = g[g.method == "adam"].copy()
    projected = g[g.method == "projected"].copy()
    cols = ["seed", "path", "state", "gauge", "week"]
    m = direct.merge(
        projected, on=cols, suffixes=("_adam", "_projected"), validate="one_to_one"
    )
    assert len(m) == len(direct) == len(projected)
    for k in ["before", "before_next", "labels", "following_labels"]:
        np.testing.assert_array_equal(m[k + "_adam"], m[k + "_projected"])
    return m


def compare(g, when, repeat):
    suffix = "" if when == "same" else "_next"
    label = "labels" if when == "same" else "following_labels"
    d = g[g[label + "_adam"] > 0]
    a = d["after" + suffix + "_adam"]
    p = d["after" + suffix + "_projected"]
    b = d["before" + suffix + "_adam"]
    blocks = (
        d.assign(
            block=(d.week - 1) // 4,
            raw=a,
            prop=p,
            raw_hits=np.int64(b - a > TOL),
            prop_hits=np.int64(b - p > TOL),
            n=1,
        )
        .groupby("block")[["raw", "prop", "raw_hits", "prop_hits", "n"]]
        .sum()
        .to_numpy()
    )
    assert len(blocks) == 13
    total = blocks.sum(0, keepdims=True)
    if repeat:
        # Resample the same contiguous four-week blocks for every method,
        # gauge and seed. All methods see the same underlying weather.
        which = np.random.default_rng(116).integers(13, size=(5000, 13))
        sums = np.concatenate([total, blocks[which].sum(1)], axis=0)
    else:
        sums = total
    raw, prop, ra, pa, n = sums.T
    losses = 100 * (prop / raw - 1)
    delta = 100 * (pa - ra) / n
    row = {
        "target": when,
        "pairs": len(d),
        "projected_lower": int((p < a - TOL).sum()),
        "adam_lower": int((a < p - TOL).sum()),
        "projected_loss_vs_adam_pct": losses[0],
        "hit_change_points": delta[0],
    }
    if repeat:
        for k, v in (("loss", losses), ("hit", delta)):
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            row.update({k + "_p025": lo, k + "_p975": hi})
    return row


def entering_state_effect(df):
    on = ["seed", "path", "week", "method", "gauge"]
    current = df[df.state == "carry"].copy()
    refreshed = df[df.state == "refreshed"].copy()
    joined = current.merge(
        refreshed, on=on, suffixes=("_carry", "_refreshed"), validate="one_to_one"
    )
    assert len(joined) == len(refreshed)
    rows = []
    for (path, method), g in joined.groupby(["path", "method"]):
        for when, k, valid in (
            ("same", "", "labels_carry"),
            ("following", "_next", "following_labels_carry"),
        ):
            d = g[g[valid] > 0]
            c = d["before" + k + "_carry"]
            r = d["before" + k + "_refreshed"]
            ca = d["after" + k + "_carry"]
            ra = d["after" + k + "_refreshed"]
            rows.append(
                {
                    "path": path,
                    "method": method,
                    "target": when,
                    "pairs": len(d),
                    "relative_loss_shift_pct": 100 * abs(c - r).sum() / c.sum(),
                    "hit_flips": int(((c - ca > TOL) != (r - ra > TOL)).sum()),
                    "opposed": int(
                        (
                            ((c - ca > TOL) & (r - ra < -TOL))
                            | ((c - ca < -TOL) & (r - ra > TOL))
                        ).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def emit(name, frame, show):
    frame.to_csv(BASE / f"{name}.csv", index=False, float_format="%.10g")
    if show:
        print(name)
        print(frame.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 902, 2026])
    opts = parser.parse_args()
    d = read("gauge", PATHS, opts.seeds)
    z = read("weeks", PATHS, opts.seeds)
    f = read("frozen", PATHS, opts.seeds)
    assert len(z) == len(opts.seeds) * 3 * 52 and len(f) == len(opts.seeds) * 3 * 4 * 16
    frozen_scores = frozen(f)
    emit("frozen_all", frozen_scores, False)
    emit("endpoint", frozen_scores[frozen_scores.week == 52], True)
    both = d[d.path.isin(CANDIDATES) & d.method.isin(CANDIDATES)].copy()
    subset = both[both.state == "carry"].copy()
    assert len(subset) == len(opts.seeds) * 2 * 2 * 52 * 8
    emit("coverage", support(subset), True)
    emit("steps", summaries(subset, ["path", "method"]), True)
    emit("per_seed", summaries(subset, ["path", "method", "seed"]), False)
    emit("trusted", summaries(subset[subset.supported == 1], ["path", "method"]), True)
    emit("refresh", entering_state_effect(both), True)
    if 101 in opts.seeds:
        controls = d[(d.path == "adam") & (d.seed == 101) & (d.state == "carry")]
        emit("controls", summaries(controls, ["method"]), True)
    paired = pair(subset)
    stats = []
    for path, g in paired.groupby("path"):
        for when in ("same", "following"):
            for seed in opts.seeds:
                stats.append(
                    {
                        "path": path,
                        "seed": seed,
                        **compare(g[g.seed == seed], when, False),
                    }
                )
            stats.append({"path": path, "seed": "all", **compare(g, when, True)})
    emit("paired", pd.DataFrame(stats), True)
    rows = []
    for (name, seed), g in z[z.path.isin(CANDIDATES)].groupby(["path", "seed"]):
        active = g[g.constrained > 0]
        rows.append(
            {
                "path": name,
                "seed": seed,
                "weeks": len(g),
                "clipped": int((g.grad_norm > 1.0).sum()),
                "empty": int((g.constrained == 0).sum()),
                "zero_updates": int((g.grad_norm == 0).sum()),
                "common": int((active.radius > 1.0e-6).sum()),
                "median_margin": float(active.radius.median()),
                "minimum_margin": float(active.radius.min()),
                "max_gap": float(active.kkt_gap.max()),
                "max_relative": float(g.grad_discrepancy.max()),
                "ratio": float(active.projection_ratio.median()),
                "step_cosine": float(active.raw_projected_cosine.median()),
            }
        )
    emit("geometry", pd.DataFrame(rows), True)
    if "relative_delta" in z:
        qa = z[z.relative_delta.notna()].copy()
        if len(qa):
            qa["speed_ratio"] = qa.dense_s / qa.separate_s
            emit(
                "derivatives",
                qa[
                    [
                        "path",
                        "seed",
                        "week",
                        "relative_delta",
                        "min_direction_cosine",
                        "dense_s",
                        "separate_s",
                        "speed_ratio",
                    ]
                ],
                False,
            )
            print("independent directions")
            print(
                qa[
                    [
                        "relative_delta",
                        "min_direction_cosine",
                        "dense_s",
                        "separate_s",
                        "speed_ratio",
                    ]
                ]
                .describe()
                .to_string()
            )


if __name__ == "__main__":
    main()
