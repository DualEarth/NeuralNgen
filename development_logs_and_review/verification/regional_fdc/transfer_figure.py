"""Display every selected gauge and seed in the spatial development panel."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from summarize_fdc import ARMS, HERE, SEEDS, study

INK = "#142f43"
MUTED = "#435c6b"
COLORS = ["#183f63", "#047c73", "#b14313"]


def plot(df, path):
    stations = sorted(df.gauge.unique())
    assert len(stations) == 4
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.65))
    fig.subplots_adjust(left=0.137, right=0.97, wspace=0.16, top=0.727, bottom=0.158)
    fig.text(
        0.038,
        0.924,
        "Skill on four watersheds excluded from fitting",
        size=20,
        weight="bold",
    )
    fig.text(
        0.038,
        0.868,
        "Water year 2012     /     Frozen models chosen on eight other gauges     /     Three seeds per loss",
        size=12,
        color=MUTED,
    )
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["nse", "abs_bias_pct", "fdc_std"],
            ["Hourly NSE", "Absolute volume bias (%)", "Normalized FDC divergence"],
            strict=True,
        )
    ):
        ax.set_title(title, fontweight="bold", color=INK, fontsize=12, pad=12)
        ax.set_ylim(3.52, -0.52)
        ax.set_yticks(range(4), labels=stations if not j else [""] * 4)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        for i in [0, 2]:
            ax.axhspan(i - 0.49, i + 0.49, color="#eff4f6", zorder=0)
        ax.grid(axis="x", color="#d8e2e8", lw=0.7, zorder=0)
        if key == "fdc_std":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(axis="x", which="both", length=0)
            ax.set_xlabel("Lower is better   (log scale)", labelpad=7, fontsize=10)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.axvline(0.5 if not j else 25, ls=(0, (3, 3)), c="#536b7b", lw=1.3)
            ax.set_xlabel(
                "Goal  ≥ 0.50" if not j else "Goal  ≤ 25%", labelpad=7, fontsize=10
            )
        for i, g in enumerate(stations):
            for lane, (arm, color) in enumerate(zip(ARMS, COLORS, strict=True)):
                x = df.loc[(df.arm == arm) & (df.gauge == g), key].to_numpy()
                assert len(x) == 3 and np.isfinite(x).all()
                y = i + 0.245 * (lane - 1)
                ax.plot([min(x), max(x)], [y, y], lw=1.6, c=color, alpha=0.85)
                ax.scatter(x, [y] * 3, s=21, ec=color, fc="white", lw=1.15, zorder=3)
                ax.scatter(
                    [np.median(x)], [y], s=51, ec="white", fc=color, lw=0.6, zorder=4
                )
        ax.margins(x=0.075)
    items = [
        Line2D([0], [0], color=c, marker="o", lw=1.8, label=l)
        for c, l in zip(
            COLORS,
            ["Hourly residual", "Residual + 0.1 FDC", "Residual + 1.0 FDC"],
            strict=True,
        )
    ]
    fig.legend(
        handles=items,
        ncol=3,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.03, 0.013),
        columnspacing=1.7,
    )
    fig.text(
        0.962,
        0.043,
        "Filled circle = median    /    Line = range",
        color=MUTED,
        ha="right",
        size=10,
    )
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    full = pd.concat([study(a, s)[0] for a in ARMS for s in SEEDS], ignore_index=True)
    plot(
        full[(full.period == "probe") & (full.policy == "selected")],
        HERE / "transfer.png",
    )
