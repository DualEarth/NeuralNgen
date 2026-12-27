"""Render local state interventions and gradient sensitivity from audited records."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from inventory import HERE, ROOT
from regime import FOCUS, GAUGE

BLUE, GREEN, RED, INK = "#245493", "#12756c", "#a43e2e", "#183347"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8798a1",
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
    }
)


def regime_plot():
    with np.load(ROOT / f"runs/regional_v11/e3/{GAUGE}_local.npz") as run:
        divides = run["divide"].tolist()
        sites = [divides.index(n) for n in (FOCUS, "cat-3309877")]
        q = run["local"][sites]
        days = pd.DataFrame(
            {"Focus": q[0], "Neighbor": q[1], "Precipitation": run["weather"][:, 0]},
            index=run["time"],
        )
    series = days.resample("MS").mean() * 24
    series.index += pd.Timedelta(days=14)
    events = pd.read_csv(HERE / "regime.csv").query("pass_count == 162")
    terrain = events[events.family.eq("terrain")].copy()
    terrain = terrain[terrain.case.str.startswith("slope_") | terrain.case.eq("base")]
    terrain["change"] = (
        terrain.slope_m_km - terrain.loc[terrain.case.eq("base"), "slope_m_km"].item()
    )
    terrain = terrain.loc[terrain.change.abs() <= 10.001].sort_values("change")
    trials = events.loc[events.start.eq("2011-10-01 00:00:00")].set_index("case")
    labels = [
        "Original inputs",
        "Dry at 288 K",
        "Dry at actual T",
        "Zero state",
        "Neighbor state",
    ]
    order = [
        "focus_from_focus",
        "focus_from_focus_dry_288K",
        "focus_from_focus_dry",
        "focus_from_zero",
        "focus_from_neighbor",
    ]
    amounts = trials.loc[order, "runoff_mm"].values
    fig = plt.figure(figsize=(11.4, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1), wspace=0.06, hspace=0.12)
    ax = fig.add_subplot(grid[0, :])
    ax.axvspan(
        pd.Timestamp("2011-10-01"),
        pd.Timestamp("2012-10-01"),
        color="#def2ed",
        alpha=0.7,
    )
    ax.bar(
        series.index,
        series.Precipitation,
        width=23,
        color="#b3c9e6",
        label="Basin precipitation",
    )
    ax.plot(
        series.index,
        series.Focus,
        color=RED,
        marker="o",
        ms=3,
        lw=2,
        label=f"Runoff at {FOCUS}",
    )
    ax.plot(
        series.index,
        series.Neighbor,
        color=GREEN,
        lw=2,
        marker=".",
        ms=4,
        label="Runoff at cat-3309877",
    )
    ax.set_title("A   Two divides receive identical hourly weather")
    ax.set_xlim(days.index[0], days.index[-1])
    ax.set_ylim(0, series.to_numpy().max() * 1.22)
    ax.set_ylabel("Monthly mean (mm/day)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.text(
        0.975,
        0.91,
        "Temporal validation",
        ha="right",
        transform=ax.transAxes,
        color=GREEN,
    )
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    ax.set_title("B   Runoff changes sharply with slope")
    ax.scatter(
        terrain.change, terrain.ratio, color=RED, s=36, label="Slope perturbation"
    )
    ax.scatter(
        0,
        terrain.loc[terrain.case.eq("base"), "ratio"].item(),
        color=INK,
        s=50,
        marker="x",
        label="Original terrain",
    )
    ax.set_xlim(-11, 11)
    ax.set_ylim(-0.23, 6.35)
    ax.axhline(1, ls="--", lw=1, color="#7893a2")
    ax.set_ylabel("Validation runoff / precipitation")
    ax.set_xlabel("Slope perturbation (m/km)")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    ax = fig.add_subplot(grid[1, 1])
    ax.set_title("C   A state swap changes annual runoff")
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, alpha=0.25)
    ax.barh(labels, amounts, color=[RED, RED, RED, GREEN, GREEN], height=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 7600)
    ax.set_xlabel("Validation runoff (mm)")
    for i, v in enumerate(amounts):
        ax.text(v + 90, i, f"{v:,.1f}", va="center", fontsize=9)
    fig.suptitle(
        "Runoff from two divides upstream of gauge 11473900, pass 162",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(HERE / "regime.png", dpi=165)
    plt.close(fig)


def context_plot():
    data = pd.read_csv(HERE / "context_audit.csv")
    assert all(x == 24 for x in data.groupby(["updates", "prior", "context"]).size())
    assert len(data) == 3 * 2 * 4 * 24
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey=True)
    titles = ["Initial weights", "Pass 72", "Pass 144"]
    series = (
        ("stale_cosine", "Stale state only", RED),
        ("truncation_cosine", "Shorter derivative only", GREEN),
        ("combined_cosine", "Both effects", BLUE),
    )
    for i, n in enumerate([72, 144]):
        for j, prior in enumerate([0, 72, 144]):
            ax = axes[i, j]
            panel = data.query("updates == @n and prior == @prior")
            if i == 0:
                ax.set_title(titles[j])
            if j == 0:
                ax.set_ylabel(f"After {n} updates\nMedian cosine")
            if i == 1:
                ax.set_xlabel("Hours before target")
            for key, label, color in series:
                values = panel.groupby("context")[key].median()
                ax.plot(
                    values.index, values.values, marker="o", color=color, label=label
                )
                ax.set_xticks(values.index)
            ax.set_ylim(
                min(
                    0,
                    data.groupby(["updates", "prior", "context"])[
                        [t[0] for t in series]
                    ]
                    .median()
                    .min()
                    .min()
                    - 0.04,
                ),
                1.05,
            )
    fig.suptitle(
        "Agreement of weekly parameter gradients", fontsize=14, fontweight="bold"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(HERE / "context.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime-only", action="store_true")
    regime_plot()
    if not parser.parse_args().regime_only:
        context_plot()
