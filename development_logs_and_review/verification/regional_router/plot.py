"""One source storm and source-only timing diagnostics from the saved tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "runs/owp_snow_distributed_v10"
GAUGE = "02472000"
NAVY, GREEN, ORANGE, GRAY = "#164976", "#00786D", "#B34E18", "#616C79"


def table(name, root=HERE):
    return pd.read_csv(root / f"{name}.csv", dtype={"gauge": str})


def make():
    hydro = table("hydrographs").query("gauge == @GAUGE")
    taps = table("responses").query("gauge == @GAUGE")
    lag = table("marginal").pivot(
        index="gauge", columns="level", values="centroid_0_119_h"
    )
    v10 = table("travel_time", SOURCE).query("gauge == @GAUGE").filter(regex="^lag_")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#96A0AB",
            "axes.labelcolor": "#162D40",
            "xtick.color": "#33475B",
            "ytick.color": "#33475B",
        }
    )
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(13.7, 4.25),
        gridspec_kw={"width_ratios": [1.28, 1.05, 1]},
        layout="constrained",
    )
    for ax in (a, b, c):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5EAF0", lw=0.8)
        ax.tick_params(length=3)
    a.set_title("A   Fixed runoff at 02472000", loc="left")
    h = hydro.lag_h
    a.plot(h, hydro.local_m3s, ls="--", color=GRAY, lw=1.4, label="Local sum")
    a.plot(h, hydro.rough075, color=GREEN, lw=1.8, label="0.75 × n")
    a.plot(h, hydro.rough125, color=ORANGE, lw=1.8, label="1.25 × n")
    a.plot(h, hydro.production, color=NAVY, lw=2.3, label="Production")
    a.plot(
        h,
        hydro.exchange300,
        ls="",
        marker="o",
        ms=4,
        markevery=6,
        mfc="white",
        mec=NAVY,
        label="5 min exchange",
    )
    a.set(
        xlim=(-24, 120),
        ylim=(0, 880),
        xticks=[-24, 0, 24, 48, 72, 96, 120],
        xlabel="Hours from peak local runoff",
        ylabel="Discharge (m³/s)",
    )
    a.legend(
        frameon=False,
        loc="upper right",
        fontsize=9,
        ncol=2,
        handlelength=1.5,
        columnspacing=0.8,
    )
    b.set_title("B   Discharge response at 02472000", loc="left")
    b.axvline(48, color="#A7B4C0", lw=1, ls=":")
    for name, color, label in [
        ("peak", NAVY, "Peak input"),
        ("typical", ORANGE, "Typical input"),
    ]:
        vals = taps[taps.level == name].filter(regex="^tap_").to_numpy().ravel()
        b.plot(
            np.arange(121),
            100 * np.r_[0, vals.cumsum()],
            color=color,
            lw=2,
            label=label,
        )
    cumulative = np.pad(v10.to_numpy().ravel(), (0, 72)).cumsum()
    b.step(
        np.arange(121),
        100 * np.r_[0, cumulative],
        where="post",
        color=GRAY,
        ls="--",
        lw=1.5,
        label="v10 kernel",
    )
    b.set(
        xlim=(0, 120),
        ylim=(0, 105),
        xticks=[0, 24, 48, 72, 96, 120],
        xlabel="Hours since perturbation began",
        ylabel="Cumulative discharge response (%)",
    )
    b.legend(frameon=False, loc="lower right", fontsize=9, handlelength=1.8)
    c.set_title("C   Timing across 41 sources", loc="left")
    c.plot([0, 53], [0, 53], ls="--", lw=1.2, color=GRAY)
    c.scatter(lag.peak, lag.typical, s=34, fc=GREEN, alpha=0.85, ec="white", lw=0.6)
    site = lag.loc[GAUGE]
    c.scatter(site.peak, site.typical, fc=ORANGE, ec="white", s=55, lw=0.7)
    c.annotate(
        GAUGE,
        (site.peak, site.typical),
        xytext=(-8, -3),
        textcoords="offset points",
        ha="right",
        color=ORANGE,
        fontsize=9,
    )
    c.set(
        xlim=(0, 53),
        ylim=(0, 53),
        xlabel="Peak input centroid lag (h)",
        ylabel="Typical input centroid lag (h)",
    )
    fig.savefig(HERE / "routing.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make()
