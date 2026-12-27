"""Show the upper percentile of two synthetic duration curves with exact runoff."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from truth.envelope import TRIALS, H, read

HERE = Path(__file__).resolve().parent
INK = "#152f43"
MUTED = "#4e6372"
BAND = "#a9d9cc"
DIRECT = "#176696"
ROUTED = "#b94318"


def extract():
    info = pd.read_csv(TRIALS / "truth.csv", dtype={"gauge": str})
    frames = []
    for g, folder in [("03455500", "synthetic_spatial"), ("08050800", "synthetic")]:
        area = info[info.gauge == g].set_index("divide").area
        x, r, w = read(folder, g, area)
        local = np.sort(x, axis=1)[:, ::-1]
        frame = pd.DataFrame(
            {
                "gauge": g,
                "rank": np.arange(1, H + 1),
                "minimum": local.min(0),
                "maximum": local.max(0),
                "direct": np.sort(w @ x)[::-1],
                "routed": np.sort(r)[::-1],
            }
        )
        frames.append(frame.head(round(H / 100)))
    z = pd.concat(frames, ignore_index=True)
    z.to_csv(HERE / "peak_ranks.csv", index=False, float_format="%.11g")
    return z


def plot(z):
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
            "axes.spines.left": False,
            "axes.edgecolor": "#c7d2db",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.077, right=0.967, wspace=0.245, top=0.685, bottom=0.205)
    fig.text(
        0.04,
        0.915,
        "A routed gauge can peak below every local maximum",
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.04,
        0.856,
        "Known synthetic runoff   /   Highest 44 of 4,368 hourly values   /   Each series sorted separately",
        fontsize=12,
        color=MUTED,
    )
    titles = [
        "Different storms set the local maxima",
        "All local peaks occur at the same hour",
    ]
    desc = [
        "03455500    •    10 divides    •    Variable rain",
        "08050800    •    12 divides    •    Shared rain",
    ]
    for i, (ax, (g, d)) in enumerate(zip(axes, z.groupby("gauge"), strict=True)):
        ax.text(0, 1.18, titles[i], fontweight="bold", size=13, transform=ax.transAxes)
        ax.text(0, 1.065, desc[i], fontsize=10.5, color=MUTED, transform=ax.transAxes)
        k = d["rank"].to_numpy()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde5eb", linewidth=0.8)
        ax.fill_between(
            k,
            d.minimum,
            d.maximum,
            facecolor=BAND,
            edgecolor="#5c9585",
            lw=0.7,
            label="Range of local runoff",
        )
        for key, style, color, label in [
            ("direct", "--", DIRECT, "Simultaneous area mean"),
            ("routed", "-", ROUTED, "Routed gauge"),
        ]:
            ax.plot(k, d[key], ls=style, color=color, lw=2.2, label=label)
            ax.scatter(
                k[:1],
                d[key].iloc[:1],
                s=38,
                c=color,
                zorder=4,
                edgecolor="white",
                lw=0.5,
            )
        ax.set_xlim(0, 44.5)
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.tick_params(length=0, pad=5)
        ax.set_ylim([0, 0.15][i], [21, 0.67][i])
        ax.set_yticks(np.arange(0, 21, 5) if not i else np.arange(2, 7) / 10)
        ax.set_ylabel("Runoff depth (mm/h)", labelpad=6)
        ax.set_xlabel("Rank from highest flow", labelpad=7)
        note = [
            "Basin peak     9.51 mm/h\nRouted peak  9.23 mm/h",
            "Basin peak     0.597 mm/h\nRouted peak  0.460 mm/h",
        ][i]
        ax.text(
            0.97,
            0.934,
            note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            linespacing=1.55,
            color=INK,
            fontsize=10.5,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.013),
        handlelength=3.3,
        columnspacing=2.8,
    )
    fig.savefig(HERE / "envelope.png", dpi=178)
    plt.close(fig)


if __name__ == "__main__":
    plot(extract())
