"""Display one explicit paired perturbation and its outlet visibility in all networks."""

import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from figures import FONT, HERE, IDENTITY, LAYERS, NEUTRAL


def load(name):
    ext = ".csv" if name == "paired" else ".csv.gz"
    df = pd.read_csv(HERE / f"conservative_{name}{ext}", dtype={"gauge": str})
    return df[df.background.eq("teacher")]


def main(plt):
    d = load("paired")
    local = load("local")
    outlet = load("channel")
    # Use the first gauge lexicographically and its most changed divide.
    g = d.gauge.min()
    winner = d[d.gauge.eq(g) & d.experiment.eq("cancelled")].iloc[0]
    div = winner.peak_change_divide
    x = local[local.gauge.eq(g) & local["divide"].eq(div) & local.relative_hour.le(36)]
    assert abs(2 * abs(x.cancelled).max() - winner.max_local_mm_h) < 1e-9
    q = outlet[
        outlet.gauge.eq(g) & outlet.relative_hour.le(36) & outlet.solver.eq("nonlinear")
    ]
    fig = plt.figure(figsize=(12.1, 7.1))
    grid = fig.add_gridspec(
        ncols=2,
        nrows=2,
        width_ratios=[1.0, 1.14],
        left=0.080,
        right=0.97,
        top=0.785,
        bottom=0.106,
        hspace=0.63,
        wspace=0.34,
    )
    a, b, c = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[:, 1]),
    )
    fig.text(
        0.035,
        0.932,
        "Different local runoff histories can produce nearly the same gauge flow",
        fontsize=15.5,
        weight="bold",
    )
    fig.text(
        0.035,
        0.881,
        "Each pair preserves every hourly basin input and every divide’s total volume.",
        fontsize=11,
    )
    for ax in (a, b, c):
        ax.set_axisbelow(True)
        ax.grid(lw=0.65, color="#e3e9ee")
        ax.tick_params(length=0, pad=5)
    for ax in (a, b):
        ax.set_xlim(0, 36)
        ax.set_xticks(np.arange(0, 37, 6))
        ax.set_xlabel("Hours from perturbation start", labelpad=5)
    a.set_title(f"Local runoff · {g}, {div}", weight="bold", loc="left", pad=10)
    a.plot(
        x.relative_hour,
        x.baseline + x.cancelled,
        color=LAYERS,
        lw=2.25,
        label="History A",
    )
    a.plot(
        x.relative_hour,
        x.baseline - x.cancelled,
        color=IDENTITY,
        lw=2.25,
        label="History B",
    )
    a.plot(
        x.relative_hour, x.baseline, color=NEUTRAL, lw=1.2, ls="--", label="Baseline"
    )
    a.set_ylabel("Runoff (mm/h)")
    a.set_ylim(top=0.272)
    a.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        columnspacing=1.3,
        handletextpad=0.4,
    )
    b.set_title(f"Absolute outlet difference · {g}", weight="bold", loc="left", pad=10)
    for label, source, color in (
        ("Permuted control", "permutation", IDENTITY),
        ("Constructed pair", "cancelled", LAYERS),
    ):
        r = q[q.experiment.eq(source)]
        b.plot(r.relative_hour, abs(r.difference), lw=2.1, label=label, color=color)
    b.set_ylabel("Gauge depth (mm/h)")
    b.set_ylim(bottom=0)
    b.legend(loc="upper right", frameon=False, fontsize=9)
    c.set_title(
        "Difference remaining after nonlinear routing",
        loc="left",
        weight="bold",
        pad=10,
    )
    pairs = (
        d.pivot(index="gauge", columns="experiment", values="nonlinear_relative_l1")
        * 100
    )
    y = np.arange(len(pairs))
    c.set_ylim(len(pairs) - 0.55, -1.14)
    c.set_yticks(y, pairs.index)
    c.set_xlim(-1, 49.8)
    c.hlines(y, pairs.cancelled, pairs.permutation, color="#b7c1ce", lw=1.6)
    c.scatter(pairs.cancelled, y, marker="D", s=56, c=LAYERS, label="Constructed pair")
    c.scatter(
        pairs.permutation, y, marker="o", s=56, c=IDENTITY, label="Permuted control"
    )
    for i, v in enumerate(pairs.cancelled):
        c.text(v + 1.25, i - 0.09, f"{v:.1f}%", fontsize=9, color=LAYERS)
    for i, v in enumerate(pairs.permutation):
        c.text(v + 1.2, i - 0.09, f"{v:.1f}%", fontsize=9, color=IDENTITY)
    c.set_xlabel("Outlet / area-weighted local absolute difference (%)", labelpad=8)
    c.legend(loc="upper center", frameon=False, ncol=2, handletextpad=0.35)
    fig.savefig(HERE / "conservative_timing.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory(dir=HERE) as config:
        os.environ["MPLCONFIGDIR"] = config
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(FONT)
        main(plt)
