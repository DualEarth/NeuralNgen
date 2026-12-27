"""Plot direct runoff skill under paired weather substitutions at 41 gauges."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figure import GREEN, INK, RED
from source_data import HERE, table


def panel(ax, year, data):
    score = data.pivot(index="gauge", columns="rain", values="nse")
    u = 1 / (2 - score.original)
    v = 1 / (2 - score.nldas)
    assert np.isfinite(u + v).all() and len(u) == 41
    stage = "validation" if year == 2012 else "fitting"
    ax.set_title(f"{year}   {stage}", fontsize=12)
    ax.set_aspect("equal")
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    ax.plot([0, 1], [0, 1], lw=1.1, color="#8198a4", ls="--")
    ax.grid(lw=0.7)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    for mask, color, y, label in [
        (v > u, GREEN, 0.95, "higher"),
        (v <= u, RED, 0.07, "lower"),
    ]:
        ax.scatter(
            u[mask],
            v[mask],
            s=49,
            color=color,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            0.04 if y > 0.5 else 0.96,
            y,
            f"{mask.sum()} {label}",
            transform=ax.transAxes,
            color=color,
            fontsize=10,
            fontweight="bold",
            ha="left" if y > 0.5 else "right",
            va="center",
            bbox={"edgecolor": "none", "facecolor": "white", "alpha": 0.85, "pad": 1},
            zorder=4,
        )
    assert (v != u).all()
    ax.text(
        0.5,
        -0.17,
        f"Mean change   {(v - u).mean():+.3f}".replace("-", "−"),
        transform=ax.transAxes,
        ha="center",
        color=INK,
        fontsize=10,
        fontweight="bold",
    )


def main():
    rows = table("water_years.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(11.7, 4.55), sharex=True, sharey=True, squeeze=True
    )
    fig.subplots_adjust(left=0.077, right=0.98, bottom=0.225, top=0.91, wspace=0.12)
    for ax, year in zip(axes, (2010, 2011, 2012), strict=True):
        panel(ax, year, rows[rows.wy == year])
    axes[0].set_ylabel("Bounded NSE with NLDAS precipitation", labelpad=10)
    fig.supxlabel("Bounded NSE with original AORC precipitation", y=0.035, fontsize=10)
    fig.savefig(HERE / "paired_rain.png", dpi=160, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    main()
