"""Compare the paired four-pass fitting trials at the fixed fourth endpoint."""

import argparse
import itertools

import numpy as np
import pandas as pd
from joint import OUT
from joint_repeat import PASSES
from joint_summary import CANDIDATES, emit
from joint_summary import read as initial


def read(kind, seeds, rates):
    parts = []
    for name, seed, drop in itertools.product(CANDIDATES, seeds, rates):
        p = OUT / f"repeat_{name}_{seed}_{drop}_{kind}.csv.gz"
        df = pd.read_csv(p, dtype={"gauge": str})
        assert (
            (df["mode"] == name).all()
            and (df.seed == seed).all()
            and (df.dropout == drop).all()
        )
        assert len(df) == (PASSES * 52 if kind == "weeks" else 32)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def pair(x, cols):
    a = x[x["mode"] == "adam"]
    b = x[x["mode"] == "projected"]
    z = a.merge(b, on=cols, suffixes=("_adam", "_projected"), validate="one_to_one")
    assert len(z) == len(a) == len(b)
    return z


def precision(a, endpoints, seeds):
    # The only deliberate change during the deterministic first pass
    # is how the disjoint watershed batches and reductions are arranged.
    raw = initial("gauge", CANDIDATES, seeds)
    pre = raw[(raw.method == "adam") & (raw.state == "carry")]
    columns = ["path", "seed", "week"]
    before = pre.groupby(columns, as_index=False).agg(
        batch_loss=("before", "sum"), batch_dry=("all_dry", "sum")
    )
    full = initial("weeks", CANDIDATES, seeds)
    old = before.merge(full[columns + ["grad_norm"]], on=columns)
    h = a[(a.dropout == 0) & (a.epoch == 1)].rename(columns={"mode": "path"})
    q = old.merge(h, on=columns, validate="one_to_one", suffixes=("_batch", "_single"))
    first = initial("frozen", CANDIDATES, seeds)
    last = (
        first[first.week == 52]
        .groupby(["path", "seed", "period"], as_index=False)
        .agg(original=("nse", "median"))
    )
    ref = endpoints[(endpoints.dropout == 0) & (endpoints.epoch == 1)].rename(
        columns={"mode": "path"}
    )
    paired = last.merge(ref, on=["path", "seed", "period"], validate="one_to_one")
    out = []
    for (path, seed), g in q.groupby(["path", "seed"]):
        z = g.sort_values("week")
        assert len(z) == 52
        diff = (z.loss - z.batch_loss).abs() / z.batch_loss
        dn = (z.grad_norm_batch - z.grad_norm_single).abs() / z.grad_norm_batch.clip(
            lower=1e-12
        )
        matched = paired[(paired.path == path) & (paired.seed == seed)]
        fit = matched[matched.period == "fit"].iloc[0]
        future = matched[matched.period == "future"].iloc[0]
        out.append(
            {
                "path": path,
                "seed": seed,
                "first_loss_fraction": diff.iloc[0],
                "first_norm_fraction": dn.iloc[0],
                "first_loss_gt1pct": z[diff > 0.01].week.min(),
                "first_loss_gt10pct": z[diff > 0.10].week.min(),
                "batch_fit_nse": fit.original,
                "split_fit_nse": fit.median_nse,
                "batch_future_nse": future.original,
                "split_future_nse": future.median_nse,
            }
        )
    emit("arithmetic", pd.DataFrame(out), True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 902, 2026])
    p.add_argument("--rates", type=int, nargs="+", default=[0, 10])
    opts = p.parse_args()
    a = read("weeks", opts.seeds, opts.rates)
    b = read("frozen", opts.seeds, opts.rates)
    steps = ["dropout", "seed", "epoch"]
    time = pair(a, [*steps, "week"])
    np.testing.assert_array_equal(time.rng_adam, time.rng_projected)
    first = time[(time.epoch == 1) & (time.week == 1)]
    for k in ("loss", "grad_norm", "eligible", "dry"):
        np.testing.assert_array_equal(first[k + "_adam"], first[k + "_projected"])
    x = (
        a.assign(
            clipped=a.grad_norm > 1,
            empty=a.eligible == 0,
            zero_grad=a.grad_norm == 0,
            moving_zero=(a.grad_norm == 0) & (a.delta_norm > 0),
        )
        .groupby([*steps, "mode"], as_index=False)
        .agg(
            loss=("loss", "mean"),
            dry=("dry", "sum"),
            clipped=("clipped", "sum"),
            empty=("empty", "sum"),
            zero_grad=("zero_grad", "sum"),
            moving_zero=("moving_zero", "sum"),
            eligible=("eligible", "sum"),
            raw_wins=("adam_first", "sum"),
            applied_wins=("applied_first", "sum"),
        )
    )
    emit("repeat_progress", x, False)
    emit(
        "repeat_update_totals",
        x.groupby(["dropout", "mode"], as_index=False)[
            [
                "dry",
                "clipped",
                "empty",
                "zero_grad",
                "moving_zero",
                "eligible",
                "raw_wins",
                "applied_wins",
            ]
        ].sum(),
        True,
    )
    cols = [*steps, "period"]
    scores = b.assign(abias=b.bias_pct.abs())
    endpoints = scores.groupby([*cols, "mode"], as_index=False).agg(
        gauges=("nse", "size"),
        median_nse=("nse", "median"),
        median_abs_bias=("abias", "median"),
        passes=("passed", "sum"),
        mean_loss=("loss", "mean"),
        inactive=("inactive", "sum"),
    )
    assert np.isfinite(endpoints.median_nse).all() and (endpoints.gauges == 8).all()
    if 0 in opts.rates:
        precision(a, endpoints, opts.seeds)
    emit("repeat_all", endpoints, False)
    emit("repeat_endpoint", endpoints[endpoints.epoch == PASSES], True)
    p = pair(scores, [*cols, "gauge"])
    assert (p.valid_adam == p.valid_projected).all()
    q = p[p.epoch == PASSES].copy()
    q = q.assign(
        nse_change=q.nse_projected - q.nse_adam,
        abias_change=q.abias_projected - q.abias_adam,
        nse_better=q.nse_projected > q.nse_adam,
        bias_better=q.abias_projected < q.abias_adam,
    )
    emit("repeat_gauges", q, False)
    comparison = q.groupby(["dropout", "period"], as_index=False).agg(
        pairs=("gauge", "size"),
        nse_better=("nse_better", "sum"),
        bias_better=("bias_better", "sum"),
        median_nse_change=("nse_change", "median"),
        median_abias_change=("abias_change", "median"),
        passes_adam=("passed_adam", "sum"),
        passes_projected=("passed_projected", "sum"),
        loss_adam=("loss_adam", "mean"),
        loss_projected=("loss_projected", "mean"),
    )
    comparison["loss_change_pct"] = 100 * (
        comparison.loss_projected / comparison.loss_adam - 1
    )
    emit("repeat_pair", comparison, True)


if __name__ == "__main__":
    main()
