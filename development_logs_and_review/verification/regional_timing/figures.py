"""Generate the paired synthetic delay figure and the fitted-gauge comparison."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INK = "#132539"
NEUTRAL = "#687589"
IDENTITY = "#c35510"
LAYERS = "#007775"
FONT = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.titlecolor": INK,
}


def series(d, level, keys, value):
    z = d[d.level.eq(level)].pivot(index="gauge", columns="method", values=value)
    return z.loc[:, keys]


def paint(ax, table, order, limits, offset):
    ax.set_axisbelow(True)
    ax.set_xlim(limits)
    ax.axvline(0, color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    y = np.arange(len(order))
    ax.grid(axis="x", lw=0.6, color="#e5e9ed")
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_yticks(y, order)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.hlines(y, limits[0], limits[1], lw=0.8, color="#e5e9ed")
    x = table.loc[order].to_numpy()
    ax.hlines(y, x[:, 0], x[:, 1], lw=1.5, color="#b1bdc7")
    for j, (marker, col, size) in enumerate(
        (("o", IDENTITY, 52), ("D", LAYERS, 45), ("X", NEUTRAL, 47))[: len(offset)]
    ):
        ax.scatter(
            x[:, j],
            y + offset[j],
            label=("Direct training", "Training with travel times", "Control")[j],
            s=size,
            marker=marker,
            color=col,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )


def synthetic(plt, df, scenario):
    d = df[df.scenario.eq(scenario)]
    order = (
        series(d.query("period=='fit'"), "pooled", ["path"], "flow_lag_h")
        .path.sort_values()
        .index.tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.9), sharey=True)
    fig.subplots_adjust(
        left=0.116, right=0.975, bottom=0.09, top=0.82, hspace=0.44, wspace=0.09
    )
    label = (
        "Replicated rain" if scenario == "replicated" else "Alternating spatial rain"
    )
    fig.text(
        0.025, 0.955, f"{label} with known local runoff", fontsize=17, weight="bold"
    )
    fig.text(
        0.025,
        0.916,
        "Positive hours indicate late predictions. The same eight networks appear in each panel.",
        fontsize=11,
    )
    for k, (name, title) in enumerate(
        (("fit", "52 fitted weeks"), ("future", "26 subsequent weeks"))
    ):
        f = d[d.period.eq(name)]
        pooled = series(f, "pooled", ["identity", "layers", "path"], "flow_lag_h")
        routed = series(
            f,
            "outlet",
            ["identity_nonlinear", "layers_nonlinear", "truth_twice"],
            "flow_lag_h",
        )
        for i, (table, what, note) in enumerate(
            (
                (pooled, "Before routing", "Relative to true basin runoff"),
                (routed, "After nonlinear routing", "Relative to the synthetic gauge"),
            )
        ):
            axis = axes[k, i]
            assert table.min().min() > -3.8 and table.max().max() < 20.8
            paint(axis, table, order, (-4, 21), [0, 0, -0.18])
            axis.set_xticks([-4, 0, 4, 8, 12, 16, 20])
            axis.set_title(
                f"{what} · {title}", loc="left", weight="bold", fontsize=11.5, pad=9
            )
            axis.set_xlabel(f"{note} (h)", fontsize=10, labelpad=6)
    handles = [
        plt.Line2D([], [], marker=mark, color=col, markersize=7, lw=0, label=label)
        for mark, col, label in (
            ("o", IDENTITY, "Direct training"),
            ("D", LAYERS, "Training with travel times"),
            ("X", NEUTRAL, "Channel delay at left, double routing at right"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.014, 0.904),
        frameon=False,
        ncol=3,
        columnspacing=1.8,
        handletextpad=0.3,
        fontsize=10,
    )
    fig.savefig(HERE / f"{scenario}_timing.png", dpi=165)
    plt.close(fig)


def measured(plt, df):
    d = df.query("scenario=='real' and period=='fit'")
    a = series(d, "outlet", ["identity_direct", "layers_direct"], "flow_lag_h")
    b = series(d, "outlet", ["identity_nonlinear", "layers_nonlinear"], "flow_lag_h")
    p = series(d, "pooled", ["path"], "flow_lag_h")
    order = p.path.sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    fig.subplots_adjust(left=0.116, right=0.97, bottom=0.14, top=0.72, wspace=0.1)
    fig.text(
        0.025,
        0.925,
        "Timing against measured flow during calibration",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.025,
        0.86,
        "Water years 2002 to 2011. Positive hours indicate late predictions.",
        fontsize=11,
    )
    mn = min(a.min().min(), b.min().min())
    mx = max(a.max().max(), b.max().max())
    limits = (min(-2, np.floor(mn) - 1), max(2, np.ceil(mx) + 1))
    for i, (table, title) in enumerate(
        ((a, "Before routing"), (b, "After nonlinear routing"))
    ):
        axis = axes[i]
        paint(axis, table, order, limits, [0, 0])
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
        axis.set_xlabel("Offset from gauge observations (h)", labelpad=6)
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.24, 1.23),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.savefig(HERE / "real_timing.png", dpi=165)
    plt.close(fig)


def main(tags):
    with TemporaryDirectory(dir=HERE) as config:
        os.environ["MPLCONFIGDIR"] = config
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(FONT)
        df = pd.read_csv(HERE / "basins.csv", dtype={"gauge": str})
        for kind in tags:
            if kind == "real":
                measured(plt, df)
            else:
                synthetic(plt, df, kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenarios", nargs="+", choices=["replicated", "spatial", "real"]
    )
    main(parser.parse_args().scenarios)
