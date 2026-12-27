"""Plot source validation runoff volume by fitting runoff ratio."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure import BLUE, GREEN, INK, RED
from source_data import HERE, table

SYMBOLS = [
    ("low", "Low", RED, "o"),
    ("middle", "Middle", GREEN, "s"),
    ("high", "High", BLUE, "^"),
]


def panel(ax, rows, stage, ranges):
    direct = 100 * rows.direct_q_over_p
    observed = 100 * rows.validation_q_over_p
    assert len(rows) == 41
    assert max(observed.max(), direct.max()) <= 90
    ax.set(xlim=(-2, 90), ylim=(-2, 90), aspect="equal")
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.grid(lw=0.7)
    ax.fill_between([0, 90], [0, 67.5], [0, 112.5], color="#eff1f2", zorder=-1)
    ax.plot([0, 90], [0, 90], lw=1, ls="--", color="#7d909d")
    for name, label, color, marker in SYMBOLS:
        group = rows.q_over_p_group == name
        ax.scatter(
            observed[group],
            direct[group],
            s=58,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.75,
            label=f"{label} fitting ratio  ({group.sum()})",
            alpha=0.92,
        )
    ax.set_title(f"Pass {stage}", fontsize=12)
    ax.text(
        0.96,
        0.05,
        f"Model IQR   {100 * ranges.loc[stage, 'direct_q_over_p_iqr']:.1f} mm",
        color=INK,
        fontsize=9,
        fontweight="bold",
        ha="right",
        transform=ax.transAxes,
    )


def main():
    data = table("regimes.csv")
    ranges = table("runoff_ratios.csv").set_index("pass_count")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.993, top=0.915, bottom=0.205, wspace=0.11)
    for ax, stage in zip(axes, (72, 144, 162), strict=True):
        panel(ax, data[data.pass_count == stage], stage, ranges)
    axes[0].set_ylabel("Direct runoff per 100 mm of precipitation (mm)", labelpad=8)
    fig.supxlabel(
        "Observed runoff per 100 mm of precipitation (mm)", y=0.086, fontsize=10
    )
    axes[1].legend(
        ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.187), columnspacing=1
    )
    fig.savefig(
        HERE / "runoff_ratios.png", dpi=160, bbox_inches="tight", pad_inches=0.1
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
