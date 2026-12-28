"""Regenerate all figures and numeric summaries from the bundled study tables."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
NAVY, TEAL, GOLD, VIOLET = "#162f48", "#00817e", "#c15a1d", "#6c5398"
GRAY, GRID = "#53687a", "#dfe5e7"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#a2b0b9",
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "path.simplify": False,
    }
)


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def maps(networks):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.35))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.905, bottom=0.175, wspace=0.053)
    cmap = LinearSegmentedColormap.from_list(
        "land", ["#edf5ed", "#aed6bd", "#67b0a4", "#22657a"]
    )
    norm = Normalize(0, 1400)
    for idx, (ax, name, label, bar, limits) in enumerate(
        zip(
            axs,
            ("carmel", "arroyo_seco"),
            ("a   Carmel River", "b   Arroyo Seco"),
            (10, 2),
            ((-3, 39, -1.5, 33.5), (-0.7, 10.95, -0.9, 8.8)),
        )
    ):
        item = networks[name]
        for elem in item["elements"]:
            ax.fill(
                *np.array(elem["polygon"]).T,
                facecolor=cmap(norm(elem["elevation"])),
                edgecolor="white",
                lw=0.5,
            )
        for elem in item["elements"]:
            for line in elem["lines"]:
                ax.plot(*np.array(line).T, color=NAVY, lw=0.58 if idx == 0 else 0.9)
        for pt, num in zip(item["points"], ((1, 2), (3,))[idx]):
            ax.scatter(
                *pt,
                s=101,
                marker="o",
                color=GOLD,
                edgecolors="white",
                linewidth=0.9,
                zorder=4,
            )
            ax.annotate(
                str(num),
                xy=pt,
                color="white",
                ha="center",
                va="center_baseline",
                weight="bold",
                fontsize=7.4,
                zorder=5,
            )
        ax.axis(limits)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(label, loc="left", pad=3)
        x0, x1, y0, y1 = limits
        y = y0 + 0.035 * (y1 - y0)
        x = x0 + 0.025 * (x1 - x0) if idx == 0 else x1 - bar - 0.03 * (x1 - x0)
        ax.plot([x, x + bar], [y, y], lw=1.4, color=NAVY, solid_capstyle="butt")
        ax.text(
            x + bar / 2,
            y + (y1 - y0) * 0.025,
            f"{bar} km",
            ha="center",
            va="bottom",
            fontsize=7.7,
        )
    cax = fig.add_axes([0.408, 0.102, 0.435, 0.037])
    fig.colorbar(
        mpl.cm.ScalarMappable(cmap=cmap, norm=norm),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 350, 700, 1050, 1400],
    )
    fig.text(0.38, 0.12, "Mean elevation (m)", ha="right", va="center")
    save(fig, "networks")


def derivatives():
    df = pd.read_csv(DATA / "routing.csv", float_precision="round_trip")
    assert (
        len(df) == 24
        and not df.duplicated(["basin", "device", "direction", "epsilon"]).any()
    )
    assert (df.reaches == df.reaches_with_gradient).all()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.63), sharey=True)
    fig.subplots_adjust(left=0.104, right=0.988, top=0.85, bottom=0.27, wspace=0.09)
    for ax, key, name in zip(
        axes, ("carmel", "arroyo_seco"), ("a   Carmel River", "b   Arroyo Seco")
    ):
        block = df[df.basin == key]
        diff = block.pivot(
            index=["direction", "epsilon"], columns="device", values="fixed_clock"
        )
        print(
            key,
            "balance (m3), percent discrepancy, CPU/GPU difference",
            block.max_abs_balance_m3.max(),
            block.relative_error.max() * 100,
            (diff.cuda - diff.cpu).abs().max(),
        )
        for eps, sign, label, color in (
            (1e-3, -1, r"$10^{-3}$", TEAL),
            (1e-5, 1, r"$10^{-5}$", GOLD),
        ):
            maxima = (
                block.loc[block.epsilon == eps]
                .groupby("direction")
                .relative_error.max()
            )
            rel = maxima.loc[["amplitude", "second_storm", "spatial"]].to_numpy() * 100
            ax.bar(
                np.arange(3) + sign * 0.17, rel, width=0.32, color=color, label=label
            )
        ax.set_title(name, loc="left")
        ax.set_xticks(
            np.arange(3), ["Overall", "Second pulse", "Spatial"], fontsize=7.7
        )
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0, 0.16)
        ax.set_yticks([0, 0.04, 0.08, 0.12, 0.16])
        ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel("Relative difference (%)")
    axes[1].tick_params(axis="y", labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [r"Step $\eta$ = " + label for label in labels],
        loc="lower center",
        ncols=2,
        borderaxespad=0.1,
    )
    save(fig, "derivatives")


def optimization():
    stats = pd.read_csv(DATA / "optimization.csv")
    assert stats.epoch.tolist() == list(range(1, len(stats) + 1))
    assert (stats.updates == 209).all()
    x = stats.epoch.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.66))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.85, bottom=0.29, wspace=0.24)
    ax, bx = axes
    ax.set_title("a   Parameter gradients", loc="left")
    bx.set_title("b   Zero runoff", loc="left")
    ax.plot(
        x,
        stats.clipped_updates,
        marker="o",
        ms=2.8,
        color=TEAL,
        lw=1.2,
        label="Clipped",
    )
    ax.plot(
        x,
        stats.zero_gradient_updates,
        marker="^",
        ms=3,
        color=GOLD,
        lw=1.1,
        label="Zero norm",
    )
    bx.bar(
        x,
        stats.zero_runoff_basin_windows,
        color=NAVY,
        width=0.72,
        label="Zero local runoff",
    )
    ax.set_ylabel("Updates per epoch")
    bx.set_ylabel("Basin windows per epoch")
    for axis in axes:
        axis.grid(axis="y", color=GRID, lw=0.65)
        axis.set_xlabel("Epoch")
        axis.set_xlim(0.3, len(x) + 0.7)
        axis.set_ylim(bottom=0)
        axis.set_xticks(range(1, 10) if len(x) == 9 else [1, *range(5, len(x) + 1, 5)])
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.265), fontsize=7.6)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.265), fontsize=7.6)
    save(fig, "optimization")
    print(
        "sums",
        stats[
            [
                "updates",
                "clipped_updates",
                "zero_gradient_updates",
                "zero_runoff_basin_windows",
            ]
        ]
        .sum()
        .to_dict(),
        "max balance",
        stats.max_abs_balance_m3.max(),
    )


def coverage():
    df = pd.read_csv(DATA / "geometry.csv", dtype={"gauge": str})
    checks = pd.read_csv(DATA / "pool.csv", dtype={"gauge": str})
    assert (checks.gauge == df.gauge).all() and (checks.reaches == df.divides).all()
    assert (checks.sensitive == df.divides).all()
    assert (checks.filter(like="max_diff_") == 0).all().all()
    print(
        "Batch test",
        checks.reaches.sum(),
        checks.cells.sum(),
        checks.max_balance_m3.max(),
    )
    names = [
        "Sespe Creek",
        "Matilija Creek",
        "Atascadero Creek",
        "Alamo Pintado Cr.",
        "Salsipuedes Creek",
        "Lopez Creek",
        "Big Sur River",
        "Nacimiento River",
        "San Lorenzo Creek",
        "Arroyo Seco nr Soledad",
        "Corralitos Creek",
        "San Lorenzo River",
    ]
    y = np.arange(len(df))
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.6, 3.85),
        sharey=True,
        gridspec_kw={"width_ratios": [0.76, 1.18]},
    )
    fig.subplots_adjust(left=0.383, right=0.973, top=0.897, bottom=0.183, wspace=0.12)
    a.set_yticks(y, [f"{n}   {g}" for n, g in zip(names, df.gauge)], fontsize=7.5)
    a.set_ylim(11.6, -0.6)
    a.set_title("a   Area error (%)", loc="left")
    b.set_title("b   Valid hours (%)", loc="left")
    for axis in (a, b):
        axis.grid(axis="x", color=GRID, lw=0.6)
        for j in range(0, len(y), 2):
            axis.axhspan(j - 0.5, j + 0.5, color="#f1f5f5", lw=0, zorder=-1)
    a.axvline(0, color=GRAY, lw=0.8)
    a.set_xlim(-5, 5)
    a.set_xticks([-5, -2.5, 0, 2.5, 5], ["−5", "−2.5", "0", "2.5", "5"])
    a.hlines(y, 0, df.area_error_pct, color=NAVY, lw=1.2)
    a.scatter(df.area_error_pct, y, s=14, color=NAVY)
    b.set_xlim(79.6, 100.55)
    b.set_xticks([80, 85, 90, 95, 100])
    for key, name, marker, col, offset in zip(
        ("train", "validation", "test"),
        ("Training", "Validation", "Test"),
        "os^",
        (TEAL, GOLD, VIOLET),
        (-0.19, 0, 0.19),
    ):
        b.scatter(
            df[key + "_coverage_pct"],
            y + offset,
            s=14,
            marker=marker,
            color=col,
            label=name,
            linewidths=0,
        )
    b.legend(
        loc="upper right",
        bbox_to_anchor=(1.03, -0.1),
        ncols=3,
        columnspacing=1,
        handletextpad=0.12,
        fontsize=7.5,
    )
    save(fig, "coverage")


def precision():
    records = pd.read_csv(DATA / "training_gradient.csv")
    assert len(records) == 32
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.68), sharey=True)
    fig.subplots_adjust(left=0.104, right=0.982, top=0.846, bottom=0.31, wspace=0.095)
    for axis, key, title in [
        (a, "recurrent", "a   Recurrent layer"),
        (b, "readout", "b   Linear readout"),
    ]:
        f = records[records.parameters == key]
        for allow, style in [(True, "--"), (False, "-")]:
            for name, lab, col, marker in (
                ("carmel", "Carmel", TEAL, "o"),
                ("arroyo_seco", "Arroyo Seco", GOLD, "s"),
            ):
                block = f[
                    (f.selection_basin == name) & (f.cudnn_tf32 == allow)
                ].sort_values("perturbation", ascending=False)
                assert len(block) == 4 and block.perturbation.nunique() == 4
                mode = "TF32" if allow else "FP32"
                axis.semilogy(
                    range(4),
                    block.relative_difference_pct,
                    ls=style,
                    color=col,
                    lw=1.2,
                    marker=marker,
                    ms=4,
                    markerfacecolor="white" if allow else col,
                    label=f"{lab}, {mode}",
                )
        axis.set_xticks(range(4), ["1", "0.5", "0.2", "0.1"])
        axis.set_xlim(-0.2, 3.2)
        axis.set_title(title, loc="left")
        axis.grid(axis="y", color=GRID, lw=0.6)
        axis.set_xlabel(r"Perturbation size (× $10^{-3}$)")
        axis.minorticks_off()
        axis.set_ylim(0.0002, 12)
        axis.set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    a.set_ylabel("Relative difference (%)")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=4,
        loc="lower center",
        fontsize=7.1,
        handlelength=1.8,
        columnspacing=1.2,
    )
    save(fig, "precision")


def periods():
    records = pd.read_csv(DATA / "periods.csv")
    windows = pd.read_csv(DATA / "windows.csv")
    if len(records) != 13 or not np.isclose(windows.fraction.sum(), 1):
        raise ValueError("Expected the regional fit with 13 gauges")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.43))
    fig.subplots_adjust(left=0.092, bottom=0.205, top=0.855, right=0.968, wspace=0.38)
    a.set_title("a   Validation / training", loc="left")
    a.set_xlabel("Mean precipitation ratio")
    a.set_ylabel("Mean discharge ratio")
    a.set_yscale("log")
    a.set_xlim(1.65, 3.64)
    a.set_ylim(2.7, 65)
    a.set_xticks([2, 2.5, 3, 3.5])
    a.set_yticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
    a.minorticks_off()
    a.grid(axis="both", color=GRID, lw=0.6)
    a.scatter(
        records.rain_ratio,
        records.flow_ratio,
        color=TEAL,
        edgecolors="white",
        linewidths=0.4,
        s=26,
        zorder=2,
    )
    high = records.loc[records.flow_ratio.idxmax()]
    a.annotate(
        "Alamo Pintado",
        (high.rain_ratio, high.flow_ratio),
        xytext=(6, -2.5),
        textcoords="offset points",
        fontsize=7.0,
    )
    b.set_title("b   Zero discharge prediction", loc="left")
    b.set_xlabel("Training window")
    b.set_ylabel("Cumulative loss (%)")
    b.set_xlim(0, 209)
    b.set_ylim(0, 103)
    b.set_xticks([0, 50, 100, 150, 209])
    b.set_yticks([0, 25, 50, 75, 100])
    b.grid(axis="y", color=GRID, lw=0.6)
    b.plot([0, 209], [0, 100], "--", color=GRAY, lw=0.95, label="Uniform share")
    b.step(
        np.r_[0, windows.window],
        np.r_[0, 100 * windows.fraction.cumsum()],
        where="post",
        color=NAVY,
        lw=1.55,
        label="Observed share",
    )
    b.legend(loc="lower right", fontsize=7.0, borderaxespad=0.4, handlelength=1.5)
    save(fig, "periods")


def flow_coverage():
    table = pd.read_csv(DATA / "usgs_daily.csv", dtype={"gauge": str})
    cases = table[table.phase == "fit"].sort_values("p95_day_coverage_pct")
    if len(cases) != 15 or not cases.gauge.is_unique:
        raise ValueError("Expected one training record per gauge")
    y = np.arange(len(cases))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.36), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.9, bottom=0.19, wspace=0.13)
    a.set_yticks(y, cases.gauge, fontsize=7.4)
    a.set_ylim(len(y) - 0.45, -0.55)
    for ax in (a, b):
        for j in range(0, len(y), 2):
            ax.axhspan(j - 0.5, j + 0.5, color="#f1f5f5", lw=0, zorder=-1)
        ax.grid(axis="x", color=GRID, lw=0.55)
    a.set_title("a   Usable hours (%)", loc="left")
    b.set_title("b   Recorded volume (%)", loc="left")
    a.set_xlim(29, 103)
    a.set_xticks([30, 45, 60, 75, 90, 100])
    a.hlines(y, cases.p95_day_coverage_pct, cases.coverage_pct, color=GRAY, lw=0.95)
    a.scatter(cases.coverage_pct, y, s=20, color=TEAL, label="All days", zorder=3)
    a.scatter(
        cases.p95_day_coverage_pct,
        y,
        s=24,
        facecolor="white",
        edgecolor=GOLD,
        marker="D",
        lw=1.15,
        label="High-flow days",
        zorder=2,
    )
    b.set_xlim(58.5, 102)
    b.set_xticks([60, 70, 80, 90, 100])
    b.hlines(y, cases.valid_hour_volume_pct, 100, color=NAVY, lw=1.0)
    b.scatter(
        cases.valid_hour_volume_pct,
        y,
        s=16,
        color=NAVY,
        label="Hourly volume / daily volume",
        zorder=2,
    )
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.088),
        ncols=2,
        handletextpad=0.1,
        columnspacing=0.55,
        fontsize=7.4,
    )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.088),
        handletextpad=0.1,
        fontsize=7.4,
    )
    save(fig, "flow_coverage")


def overlap():
    """Illustrate two consecutive 168 h windows and a 336 h context."""
    fig, ax = plt.subplots(figsize=(6.58, 1.25))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(-475, 375), ylim=(-0.14, 2.50))
    ax.axis("off")
    for tick in range(-336, 337, 168):
        ax.plot([tick, tick], [0.1, 1.79], lw=0.65, color="#c3d4db", zorder=0)
        ax.text(
            tick,
            2.05,
            f"{tick:+d} h" if tick else "0 h",
            ha="center",
            fontsize=8,
            color=GRAY,
        )
    for row, y in enumerate((1.38, 0.41)):
        left = -336 + 168 * row
        ax.text(-465, y, f"Update {row + 1}", weight="bold", va="center", fontsize=8.5)
        for x, length, fill, color, label in (
            (left, 336, "#d9eeed", NAVY, "336 h of history"),
            (left + 336, 168, TEAL, "white", "Scored hours"),
        ):
            ax.barh(y, length, left=x, height=0.54, color=fill, linewidth=0, zorder=1)
            ax.text(
                x + length / 2,
                y,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=8.25,
            )
    ax.annotate(
        "",
        xy=(-168, 0.65),
        xytext=(-168, 1.13),
        arrowprops={
            "arrowstyle": "-|>",
            "color": GOLD,
            "lw": 1.35,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.text(
        -152,
        0.89,
        "Carry hidden and cell states",
        va="center",
        fontsize=7.7,
        color="#93430f",
    )
    fig.savefig(FIG / "overlap.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    import plot_ngiab
    import plot_transfer

    overlap()
    plot_ngiab.main()
    plot_transfer.plot(plot_transfer.load(refresh=False, check=False))
    flow_coverage()
    periods()
    precision()
    coverage()
    maps(json.loads((DATA / "networks.json").read_text()))
    derivatives()
    optimization()
    masks = pd.read_csv(DATA / "masks.csv")
    assert np.max(abs(masks.unit_residual_loss - 1 / 3)) < 1e-12
    bmi = pd.read_csv(DATA / "bmi.csv")
    cols = [
        "max_abs_local_mm_h",
        "max_abs_lateral_m3s",
        "max_abs_reach_m3s",
        "max_abs_outlet_m3s",
    ]
    assert (bmi.loc[bmi.comparison == "restart_vs_bmi", cols] == 0).all().all()
    print(bmi.groupby(["comparison", "basin"])[cols].max().to_string())


if __name__ == "__main__":
    main()
