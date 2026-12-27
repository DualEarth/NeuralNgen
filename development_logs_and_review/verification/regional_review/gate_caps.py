"""First-pass sensitivity to cap 5 under the same CPU data, masks and weights."""

from itertools import product

import numpy as np
from gate_summary import HERE, emit, read, scalar_exposure, summarize, table


def main():
    names = [
        f"{name}_{seed}_1" for name, seed in product(("base", "cap5"), (101, 902, 2026))
    ]
    scores = read([HERE / f"{n}_scores.csv" for n in names])
    steps = read([HERE / f"{n}_steps.csv.gz" for n in names])
    rows = read([HERE / f"{n}_weekly.csv.gz" for n in names])
    assert len(rows) == 6 * 3790 and len(steps) == 522 * 6 and len(scores) == 16 * 6
    assert steps.groupby(["seed", "week"]).rng.nunique().eq(1).all()
    starts = steps[steps.week == 1]
    for field in ("loss", "grad_norm", "zero"):
        assert starts.groupby("seed")[field].nunique().eq(1).all()
    totals = summarize("cap", names, False)
    joined = rows.merge(
        steps[["path", "seed", "week", "grad_norm"]],
        on=["path", "seed", "week"],
        validate="many_to_one",
    )
    keys = ["seed", "path"]
    clipping = table(joined, keys, scalar_exposure)
    cap = steps.path.map({"base": 1.0, "cap5": 5.0})
    meta = (
        steps.assign(clipped=steps.grad_norm > cap)
        .groupby(keys, as_index=False)
        .agg(
            clipped=("clipped", "sum"),
            updates=("week", "size"),
            moving_loss=("loss", "mean"),
            peak_norm=("grad_norm", "max"),
        )
    )
    meta = meta.merge(clipping, on=keys, validate="one_to_one")
    meta = meta.merge(
        totals[keys + ["zero_positive", "zero_depth_pct", "zero_loss_pct"]],
        on=keys,
        validate="one_to_one",
    )
    emit("cap_updates", meta)
    perf = (
        scores.assign(abias=scores.bias.abs())
        .groupby(["period", *keys], as_index=False)
        .agg(
            gauges=("gauge", "size"),
            nse=("nse", "median"),
            absolute_bias=("abias", "median"),
            joint=("passed", "sum"),
            loss=("loss", "mean"),
        )
    )
    assert (perf.gauges == 8).all()
    emit("cap_scores", perf)
    pair = scores[scores.path == "base"].merge(
        scores[scores.path == "cap5"],
        on=["seed", "gauge", "period"],
        suffixes=("_1", "_5"),
        validate="one_to_one",
    )
    assert len(pair) == 48
    delta = pair.assign(
        nse_diff=pair.nse_5 - pair.nse_1,
        bias_diff=pair.bias_5.abs() - pair.bias_1.abs(),
        improved=pair.nse_5 > pair.nse_1,
        bias_better=pair.bias_5.abs() < pair.bias_1.abs(),
    )
    summary = delta.groupby("period", as_index=False).agg(
        pairs=("gauge", "size"),
        nse_better=("improved", "sum"),
        bias_better=("bias_better", "sum"),
        median_nse_delta=("nse_diff", "median"),
        median_abs_bias_delta=("bias_diff", "median"),
        mean_loss_1=("loss_1", "mean"),
        mean_loss_5=("loss_5", "mean"),
        passed_1=("passed_1", "sum"),
        passed_5=("passed_5", "sum"),
    )
    summary["loss_delta_pct"] = 100 * (summary.mean_loss_5 / summary.mean_loss_1 - 1)
    assert np.isfinite(summary.loss_delta_pct).all()
    emit("cap_pairs", summary)
    for data in (meta, perf, summary):
        print(data.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
