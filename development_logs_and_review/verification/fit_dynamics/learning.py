"""Compare fixed-weight fits at identical pass budgets, using archived scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PALETTE = {"both_twice": "#0065ad", "lumped144": "#b6500b"}
STYLE = {101: "-", 902: "--"}


def paired():
    """Pair routed, fully distributed predictions with the no-channel controls."""
    dist = pd.read_csv(HERE / "benchmark_gauges.csv", dtype={"gauge": str})
    dist = dist[(dist.stage == "refined") & dist.run.str.startswith("response_")]
    keys = ["seed", "gauge"]
    dist = dist[keys + ["panel", "valid", "nse", "volume_bias_pct", "passed"]]
    lump = pd.read_csv(HERE / "direct_gauges.csv", dtype={"gauge": str})
    lump = lump[(lump.tag == "lumped144_refined") & (lump.epoch == 18)]
    lump = lump[keys + ["hours", "nse", "bias", "good"]].rename(
        columns={"hours": "valid", "bias": "volume_bias_pct", "good": "passed"}
    )
    result = dist.merge(
        lump,
        how="outer",
        on=keys + ["valid"],
        suffixes=("_distributed", "_lumped"),
        validate="one_to_one",
    )
    if len(result) != 36 or result.isna().any().any():
        raise ValueError("Expected three matched 12-gauge fits")
    result["nse_change"] = result.nse_distributed - result.nse_lumped
    result["abs_bias_change_pct"] = (
        result.volume_bias_pct_distributed.abs() - result.volume_bias_pct_lumped.abs()
    )
    result.to_csv(HERE / "paired.csv", index=False, float_format="%.9g")


def plot():
    data = pd.read_csv(HERE / "direct_curves.csv")
    data = data[
        (data.panel == "both")
        & (data.family == "local")
        & data.tag.isin(PALETTE)
        & data.seed.isin(STYLE)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.739, bottom=0.185, wspace=0.18)
    ink = "#182b40"
    gray = "#506174"
    fig.text(
        0.038,
        0.925,
        "Hourly runoff fitting before channel transport",
        fontsize=16.0,
        weight="bold",
        color=ink,
    )
    handles = [
        Line2D([], [], color=PALETTE[key], label=label, lw=2.5)
        for key, label in [
            ("both_twice", "276 divides"),
            ("lumped144", "12 lumped inputs"),
        ]
    ]
    handles += [
        Line2D([], [], color=gray, ls=style, label=f"Seed {seed}", lw=1.7)
        for seed, style in STYLE.items()
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.91),
        labelcolor=gray,
        fontsize=10.0,
    )
    for ax, (field, title) in zip(
        axes,
        [
            ("median_nse", "Median hourly NSE"),
            ("pass_count", "Gauges meeting both criteria"),
        ],
    ):
        for tag, color in PALETTE.items():
            for seed, style in STYLE.items():
                run = data[(data.tag == tag) & (data.seed == seed)].sort_values("epoch")
                if (
                    len(run) != 15
                    or (run.gauges != 12).any()
                    or (run.updates != 52).any()
                ):
                    raise ValueError(f"Incomplete curve for {tag} with seed {seed}")
                ax.plot(
                    run.epoch,
                    run[field],
                    marker="o",
                    ms=3.3,
                    lw=1.6,
                    color=color,
                    ls=style,
                    alpha=0.95,
                )
        ax.set_title(title, loc="left", fontsize=11.5, color=ink, weight="bold", pad=9)
        ax.set_xlim(-1, 146)
        ax.set_xticks(np.arange(0, 145, 24))
        ax.tick_params(axis="both", length=0, labelsize=9.5, colors=gray, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9e2eb", linewidth=0.8)
        ax.set_xlabel("Training pass", color=gray, fontsize=10, labelpad=6)
    axes[0].set_ylim(min(-0.15, data.median_nse.min() - 0.01), 1.025)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[1].set_ylim(-0.3, 12.3)
    axes[1].set_yticks(range(0, 13, 3))
    fig.text(
        0.038,
        0.026,
        "Each pass includes 52 weekly updates. Each point uses one fixed model on the full fitting record.",
        fontsize=9.0,
        color=gray,
    )
    fig.savefig(HERE / "learning.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    paired()
    plot()
