"""See how strongly one gauge or seed influences the measured FDC tradeoff."""

import pandas as pd
from summarize_fdc import HERE, SEEDS, load, write


def reduced(group):
    for leave in ("gauge", "seed"):
        for value in sorted(group[leave].unique()):
            frame = group[group[leave] != value]
            yield {
                "exclude": leave,
                "value": str(value),
                "n": len(frame),
                "net_passes": frame.passed.sum(),
                "delta_nse": frame.nse.median(),
                "delta_abs_bias_pct": frame.abs_bias_pct.median(),
                "delta_fdc": frame.fdc_std.median(),
            }


def measured():
    df = load(HERE / "paired_delta.csv")
    rows = []
    for (arm, period, policy), group in df.groupby(["arm", "period", "policy"]):
        for row in reduced(group):
            rows.append({"arm": arm, "period": period, "policy": policy, **row})
    compact = pd.DataFrame(rows)
    write(compact, "sensitivity")
    display = compact.query("policy=='selected' and period!='fit'")
    print(
        display.groupby(["period", "arm", "exclude"])[
            ["net_passes", "delta_nse", "delta_abs_bias_pct"]
        ]
        .agg(["min", "max"])
        .round(4)
        .to_string()
    )


def spatial():
    df = pd.concat([load(HERE / f"local_networks_{s}.csv") for s in SEEDS])
    keys = ["gauge", "seed", "period"]
    cols = [
        "anomaly_skill",
        "mean_depth_nse",
        "median_local_nse",
        "median_local_abs_bias_pct",
        "passed",
        "weighted_sse",
    ]
    paired = df[df.arm != "control"].merge(
        df[df.arm == "control"][keys + cols],
        on=keys,
        suffixes=("", "_base"),
        validate="many_to_one",
    )
    assert len(paired) == 8 * 3 * 2 * 2
    for col in cols:
        paired[col] -= paired[col + "_base"]
    write(paired[keys + ["arm"] + cols], "local_delta")
    display = paired[paired.period == "future"]
    print(display.groupby("arm")[cols].median().round(5).to_string())
    print((display[cols] > 0).groupby(display.arm).sum().to_string())
    print(
        display.groupby(["arm", "gauge"])
        .anomaly_skill.median()
        .unstack()
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    measured()
    spatial()
