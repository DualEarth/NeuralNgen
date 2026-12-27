"""Check archived controls and compare selection with a common final pass."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRIALS = HERE.parent / "regional_trials"
MEASURES = [
    "nse",
    "abs_bias_pct",
    "abs_lag_h",
    "r",
    "fdc_std",
    "fdc_mm_h",
    "w1_pct_obs",
    "low_err",
    "median_err",
    "high_err",
    "peak_err",
    "direct_nse",
    "observed_outside_pct",
    "observed_outside5_pct",
    "observed_gap_pct_obs",
    "local_width_mm_h",
    "local_spread_mm_h",
    "direct_outside_pct",
    "routed_outside_pct",
]
ARMS = ["control", "light", "equal"]
SEEDS = (101, 211, 353)


def load(path):
    return pd.read_csv(path, dtype={"gauge": str})


def write(df, name):
    df.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g")


def study(arm, seed):
    path = f"{arm}_{seed}.csv"
    d = load(HERE / f"replay_{path}")
    h = load(HERE / f"passes_{path}")
    assert all((a.arm == arm).all() and (a.seed == seed).all() for a in (d, h))
    assert h.pass_count.tolist() == list(range(1, 15)) and (h.updates == 522).all()
    assert not d.duplicated(["step", "period", "gauge"]).any()
    assert (d.groupby("step").digest.nunique() == 1).all()
    assert np.isfinite(d[["nse", "abs_bias_pct", "fdc_std", "w1_pct_obs"]]).all().all()
    assert (d.passed == ((d.nse >= 0.5) & (d.abs_bias_pct <= 25))).all()
    assert (d.abs_bias_pct <= d.w1_pct_obs + 1e-7).all()
    v = d[d.period == "future"]
    assert v.groupby("step").size().to_dict() == {7: 8, 10: 8, 14: 8}
    best = min(
        (-g.passed.sum(), -g.nse.median(), g.abs_bias_pct.median(), k)
        for k, g in v.groupby("step")
    )[-1]
    assert (d.selected == (d.step == best)).all()
    for j in [best, 14]:
        assert d[d.step == j].groupby("period").size().to_dict() == {
            "fit": 8,
            "future": 8,
            "probe": 4,
        }
    assert set(v.gauge).isdisjoint(d[d.period == "probe"].gauge)
    assert d[d.period == "fit"].groupby("step").divides.sum().eq(116).all()
    if arm == "control":
        ref = load(TRIALS / "paired_final.csv")
        ref = ref[(ref.panel == "pilot") & (ref.seed == seed)]
        test = d[(d.step == 14) & (d.period != "fit")].merge(
            ref, on=["seed", "period", "gauge", "valid"], validate="one_to_one"
        )
        assert len(test) == 12
        for col, old in [
            ("nse", "nse"),
            ("bias_pct", "bias"),
            ("passed", "pass"),
            ("lag_h", "lag"),
        ]:
            np.testing.assert_allclose(
                test[col], test["regional_" + old], atol=1e-8, rtol=1e-8
            )
        if seed == 101:
            ref = load(TRIALS / "workflow.csv").rename(columns={"pass_count": "step"})
            test = d.merge(
                ref,
                on=["period", "gauge", "step", "valid", "passed", "selected"],
                validate="one_to_one",
            )
            assert len(test) == 52
            np.testing.assert_allclose(test.nse_x, test.nse_y, atol=1e-5, rtol=1e-5)
    return pd.concat(
        [
            d[d.selected].assign(policy="selected"),
            d[d.step == 14].assign(policy="terminal"),
        ]
    ), h


def summarize(frame, keys):
    cols = ["pairs", "gauges", "passed", "lag_defined"]
    gp = frame.groupby(keys, sort=False)
    a = gp.agg(
        pairs=("gauge", "size"),
        gauges=("gauge", "nunique"),
        passed=("passed", "sum"),
        lag_defined=("abs_lag_h", "count"),
    )
    return a[cols].join(gp[MEASURES].median()).reset_index()


def compare(d):
    index = ["seed", "period", "policy", "gauge", "valid", "divides"]
    fields = ["step", "passed", *MEASURES]
    paired = d[d.arm != "control"].merge(
        d[d.arm == "control"][index + fields],
        on=index,
        suffixes=("", "_base"),
        validate="many_to_one",
    )
    assert len(paired) == len(d) * 2 // 3
    for f in fields[1:]:
        paired[f] = paired[f] - paired[f + "_base"]
    paired = paired[["policy", "arm", "seed", "period", "gauge", "step_base", *fields]]
    keys = ["policy", "period", "arm"]
    gp = paired.groupby(keys, sort=False)
    summary = gp.agg(
        gained=("passed", lambda a: (a > 0).sum()),
        lost=("passed", lambda a: (a < 0).sum()),
        nse_better=("nse", lambda a: (a > 0).sum()),
        bias_better=("abs_bias_pct", lambda a: (a < 0).sum()),
        fdc_better=("fdc_std", lambda a: (a < 0).sum()),
    )
    summary["fdc_and_nse_better"] = (
        paired.assign(both=(paired.fdc_std < 0) & (paired.nse > 0))
        .groupby(keys)
        .both.sum()
    )
    return paired, summary.join(gp[MEASURES].median()).reset_index()


def main():
    data, logs = zip(*(study(a, s) for s in SEEDS for a in ARMS), strict=True)
    d, h = pd.concat(data, ignore_index=True), pd.concat(logs, ignore_index=True)
    assert all(
        g.valid.nunique() == 1 and g.mean_obs_mm_h.nunique() == 1
        for _, g in d.groupby(["period", "gauge"])
    )
    keys = ["policy", "period", "arm"]
    summary = summarize(d, keys)
    by_seed = summarize(d, [*keys, "seed", "step"])
    by_gauge = summarize(d, [*keys, "gauge"])
    paired, diff = compare(d)
    runtime = h.groupby("arm", sort=False).agg(
        passes=("updates", "size"),
        updates=("updates", "sum"),
        total_s=("seconds", "sum"),
        median_pass_s=("seconds", "median"),
        clipped=("clipped", "sum"),
        zero_gradient=("zero_gradient", "sum"),
        inactive_divide_passes=("divides_without_positive_signal", "sum"),
    )
    runtime["clipped_pct"] = 100 * runtime.clipped / runtime.updates
    runtime["extra_time_pct"] = 100 * (
        runtime.total_s / runtime.loc["control", "total_s"] - 1
    )
    for path, table in [
        ("summary", summary),
        ("by_seed", by_seed),
        ("by_gauge", by_gauge),
        ("paired_delta", paired),
        ("paired_summary", diff),
        ("time", runtime.reset_index()),
    ]:
        write(table, path)
    print(summary.iloc[:, :13].round(5).to_string(index=False))
    print(diff.iloc[:, :14].round(5).to_string(index=False))
    print(runtime.round(4).to_string())


if __name__ == "__main__":
    main()
