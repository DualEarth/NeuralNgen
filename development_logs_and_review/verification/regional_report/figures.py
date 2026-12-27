"""Make the main report figures from saved diagnostics. All dates follow UTC."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
V = HERE.parent / "regional_replay"
T = HERE.parent / "regional_trials"
I = HERE.parent / "regional_inputs"
WORK = HERE.parents[2] / "runs/regional_v11"
INK, TEAL, RUST = "#122f44", "#00786d", "#bc4c22"
GOLD, BLUE, GREY, GRID = "#af6a07", "#4875b0", "#546c77", "#d8e2e4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.labelcolor": GREY,
        "axes.titlecolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
    }
)


def write(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=205, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def millers():
    with np.load(WORK / "trials/hydraulic/event/08082700.npz") as f:
        t = pd.DatetimeIndex(f["time"])
        assert t[0] == pd.Timestamp("2011-10-01") and len(t) == 8784
        d = pd.DataFrame({key: f[key] for key in f.files if key != "time"}, index=t)
    windows = [("2011-10-05", "2011-10-13"), ("2012-09-10", "2012-09-18")]
    titles = ["Early October 2011", "Mid-September 2012"]
    fig, axes = plt.subplots(
        2, 2, sharex="col", figsize=(9.1, 4.4), gridspec_kw={"height_ratios": [1, 1.75]}
    )
    fig.subplots_adjust(hspace=0.22, wspace=0.18, bottom=0.18)
    for j, (a, b) in enumerate(windows):
        sub = d.loc[(d.index >= a) & (d.index < b)]
        top, bottom = axes[:, j]
        top.set_title(titles[j])
        for ax in [top, bottom]:
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.set_xlim(sub.index[0], sub.index[-1])
        for i, (key, label, color) in enumerate(
            [("original_p", "AORC", TEAL), ("nldas_p", "NLDAS", GOLD)]
        ):
            rain = sub[key].resample("6h").sum()
            top.bar(
                rain.index + pd.to_timedelta(1.5 + 3 * i, unit="h"),
                rain,
                width=0.11,
                color=color,
                label=label,
            )
        for key, label, color, style in [
            ("original_direct", "AORC direct", GREY, ":"),
            ("original_q", "AORC routed", TEAL, "-"),
            ("nldas_q", "NLDAS routed", GOLD, "--"),
            ("y", "Gauge", INK, "-"),
        ]:
            bottom.plot(
                sub.index,
                sub[key],
                lw=2 if key == "y" else 1.65,
                color=color,
                ls=style,
                label=label,
            )
        bottom.set_ylim(bottom=-0.02 * bottom.get_ylim()[1])
        bottom.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        top.legend(
            ncols=2,
            loc="upper right",
            handlelength=1,
            handletextpad=0.45,
            columnspacing=1,
            bbox_to_anchor=(1.02, 1.13),
        )
    axes[0, 0].set_ylabel("Rain (mm / 6 h)")
    axes[1, 0].set_ylabel("Flow (m³/s)")
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        handlelength=2.3,
    )
    write(fig, "millers")


def checkpoints():
    """One connected pair per point estimate. Medians over the same 41 gauges."""
    d = pd.read_csv(V / "summary.csv")
    assert len(d) == 12 and d.gauges.eq(41).all()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.32))
    fig.subplots_adjust(wspace=0.23, left=0.12, right=0.98, top=0.88, bottom=0.23)
    for j, (ax, field, title) in enumerate(
        zip(
            axes,
            ["median_nse", "med_lag_h"],
            ["Median hourly NSE", "Median lag in hours"],
        )
    ):
        ax.set_title(title)
        ax.set_ylim(-0.45, 6.25)
        ax.set_yticks(
            [5.7, 4.7, 3.7, 2, 1, 0],
            ["Fit     72", "144", "162", "WY2012     72", "144", "162"]
            if j == 0
            else ["72", "144", "162"] * 2,
        )
        ax.grid(axis="x")
        ax.axhline(2.83, color=GRID, linewidth=0.8)
        if j == 0:
            ax.set_xlim(-0.02, 1.10)
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1])
        else:
            ax.set_xlim(-8, 12)
            ax.set_xticks([-8, -4, 0, 4, 8, 12])
            ax.axvline(0, c=GREY, linewidth=0.8, linestyle="--")
        for period, y in [("fit", 5.7), ("validation", 2)]:
            for i, num in enumerate([72, 144, 162]):
                frame = d.loc[(d.period == period) & (d.pass_count == num)].set_index(
                    "mode"
                )
                a, b = frame.loc[["direct", "routed"], field]
                height = y - i
                ax.plot([a, b], [height, height], color="#a5bcc7", lw=2, zorder=1)
                for value, direction, color, marker, label in [
                    (a, 1 if a > b else -1, RUST, "o", "Before routing"),
                    (b, 1 if b >= a else -1, TEAL, "D", "After routing"),
                ]:
                    ax.scatter(
                        value,
                        height,
                        c=color,
                        marker=marker,
                        s=41,
                        zorder=3,
                        label=label if (period, i) == ("fit", 0) else None,
                    )
                    text = (
                        f"{value:.3f}"
                        if j == 0
                        else f"{value:+.0f}"
                        if value != 0
                        else "0"
                    )
                    ax.annotate(
                        text,
                        (value, height),
                        xytext=(direction * 7, 0),
                        textcoords="offset points",
                        ha="left" if direction > 0 else "right",
                        va="center",
                        color=color,
                        fontsize=9.5,
                        fontweight="bold",
                    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncols=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        handlelength=1,
    )
    write(fig, "checkpoints")


def matched():
    """Pair one point per gauge in the common fixed-seed comparison."""
    d = pd.read_csv(HERE / "endpoints.csv", dtype={"gauge": str})
    from matplotlib.lines import Line2D

    def norm(nse):
        return 1 / (2 - nse)

    ticks = np.array([-np.inf, -5.0, -1.0, 0.0, 0.5, 0.8, 1.0])
    labels = ["−∞", "−5", "−1", "0", "0.5", "0.8", "1"]
    fig, axes = plt.subplots(1, 2, figsize=(9.25, 4.9))
    fig.subplots_adjust(bottom=0.245, left=0.09, right=0.983, wspace=0.215, top=0.875)
    for ax, period, title in zip(
        axes,
        ("future", "probe"),
        ("Training basins", "Development probes"),
        strict=True,
    ):
        m = d[d.period == period].sort_values("passed_decade")
        ax.set_title(f"{title}   ·   {len(m)} gauges")
        ax.plot([0, 1], [0, 1], color="#91a5b2", lw=1.3, zorder=1)
        for v in (norm(0.5),):
            ax.axvline(v, color=GREY, ls=(0, (3, 3)), lw=0.9, zorder=1)
            ax.axhline(v, color=GREY, ls=(0, (3, 3)), lw=0.9, zorder=1)
        for _, r in m.iterrows():
            face = TEAL if r.passed_decade else RUST
            ax.scatter(
                norm(r.nse_short),
                norm(r.nse_decade),
                s=63,
                marker="o" if r.panel == "pilot" else "s",
                c=face,
                edgecolor="white",
                linewidths=0.85,
                zorder=3,
                alpha=0.90,
            )
        ax.set_xticks(norm(ticks), labels)
        ax.set_yticks(norm(ticks), labels)
        ax.set_xlim(-0.012, 1.012)
        ax.set_ylim(-0.012, 1.012)
        ax.set_aspect("equal")
        ax.grid()
        ax.set_xlabel("Short fit NSE")
        ax.text(
            0.052,
            0.935,
            "Higher after decade fit",
            transform=ax.transAxes,
            fontsize=9.7,
            color=GREY,
        )
        ax.text(
            0.94,
            0.06,
            "Lower",
            transform=ax.transAxes,
            fontsize=9.7,
            color=GREY,
            ha="right",
        )
    axes[0].set_ylabel("Decade fit NSE")
    fig.legend(
        handles=[
            Line2D(
                [], [], ls="none", marker=mark, markersize=7, color=color, label=label
            )
            for mark, color, label in (
                ("o", INK, "Panel 1"),
                ("s", INK, "Panel 2"),
                ("o", TEAL, "Decade fit qualifies"),
                ("o", RUST, "Below one or both targets"),
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        handletextpad=0.3,
        columnspacing=1.2,
        ncol=4,
    )
    write(fig, "endpoints")


def response():
    d = pd.read_csv(T / "pulse_days.csv")
    assert len(d) == 2196
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.35))
    fig.subplots_adjust(bottom=0.258, left=0.08, right=0.984, wspace=0.198, top=0.87)
    for ax, clock, title, limit in zip(
        axes, ("short", "decade"), ("Short fit", "Decade fit"), (119, 13.2), strict=True
    ):
        g = d[d.history == clock]
        ax.axhline(12.0, ls="--", color=GREY, lw=1.25)
        ax.text(
            181,
            12 + limit * 0.012,
            "12 mm added",
            fontsize=9,
            ha="right",
            va="bottom",
            color=GREY,
        )
        for seed, color in [(101, RUST), (211, BLUE), (353, TEAL)]:
            x = g[(g.weather == "observed") & (g.seed == seed)]
            assert len(x) == 183
            ax.plot(
                np.r_[0, x.day],
                np.r_[0, x.difference_mm],
                color=color,
                label=f"Seed {seed}",
                lw=2.0,
            )
        dry = g[(g.weather == "no_later_precipitation") & (g.seed == 101)]
        ax.plot(
            np.r_[0, dry.day],
            np.r_[0, dry.difference_mm],
            color=RUST,
            ls=(0, (1.7, 1.7)),
            lw=2,
            label="Seed 101 with later rain removed",
        )
        ax.set_title(title)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.set_xlim(0, 183)
        ax.set_ylim(-0.005 * limit, limit)
        ax.set_yticks(
            [0, 20, 40, 60, 80, 100] if clock == "short" else [0, 2, 4, 6, 8, 10, 12]
        )
        ax.grid(axis="y")
        ax.set_xlabel("Days after April 1")
    axes[0].set_ylabel("Cumulative extra runoff (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=4,
        handlelength=2.1,
        columnspacing=1.8,
        bbox_to_anchor=(0.5, 0.025),
    )
    write(fig, "response")


def chronology():
    data = pd.read_csv(
        T / "whole_calendar.csv", parse_dates=["first_target", "last_target"]
    )
    unit = pd.Timedelta(hours=1)
    origin = data.first_target.iloc[0]
    first = ((data.first_target - origin) / unit).to_numpy(int)
    stop = ((data.last_target - origin) / unit).to_numpy(int) + 1
    np.testing.assert_array_equal(stop[:-1], first[1:])
    assert stop[-1] == 87648 and len(data) == 522
    context = 336
    fig, ax = plt.subplots(figsize=(9.1, 3.55))
    left = first - context
    carry = stop - context
    for j in range(4):
        level = 3 - j
        lo, mid, start, hi = left[j], carry[j], first[j], stop[j]
        for a, b, color, label, ink in [
            (lo, mid, INK, "Advance", "white"),
            (mid, start, "#d9e8eb", "Recompute", INK),
            (start, hi, TEAL, "Score", "white"),
        ]:
            ax.barh(
                level,
                b - a,
                left=a,
                height=0.51,
                color=color,
                edgecolor="white",
                linewidth=1,
            )
            ax.text(
                (a + b) / 2,
                level,
                label,
                fontsize=10.5,
                ha="center",
                va="center",
                color=ink,
                weight="bold",
            )
        if j < 3:
            ax.plot(mid, level - 0.25, "o", ms=4.5, color=RUST)
            ax.annotate(
                "",
                (mid, level - 0.76),
                (mid, level - 0.24),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": RUST,
                    "lw": 1.6,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
            ax.text(
                mid + 13,
                level - 0.50,
                "Carry both states",
                va="center",
                color=RUST,
                fontsize=9.1,
            )
    ax.set_yticks([3, 2, 1, 0], ["Update 1", "Update 2", "Update 3", "Update 4"])
    ax.set_xticks([-336, -169, 0, 167, 335, 503, 671])
    ax.set_ylim(-0.51, 3.64)
    ax.set_xlim(-349, 684)
    ax.grid(axis="x")
    ax.set_title("Four successive updates on the same divide")
    ax.set_xlabel("Hour relative to 00 UTC on October 1, 2001", labelpad=8)
    write(fig, "chronology")


def timing():
    d = pd.concat(
        [
            pd.read_csv(T / f"transport_{name}_101.csv", dtype={"gauge": str})
            for name in ["pilot", "confirm"]
        ]
    )
    d = d[(d["mode"] == "sv") & (d.period != "fit")]
    assert d.gauge.is_unique and len(d) == 33
    assert d.lag_h_travel.notna().all() and d.lag_h_instant.notna().all()
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 5.5), sharex=True)
    fig.subplots_adjust(wspace=0.34, bottom=0.18, top=0.82, left=0.104, right=0.976)
    for i, (role, title) in enumerate(
        [("future", "20 fitting outlets"), ("probe", "13 spatial probes")]
    ):
        ax = axes[i]
        rows = d[d.period == role].sort_values(["lag_h_instant", "gauge"])
        y = np.arange(len(rows))
        ax.set_title(title, pad=9)
        ax.set_yticks(y, rows.gauge.tolist(), fontsize=8.6)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(-25.4, 25.4)
        ax.set_xticks(np.arange(-24, 25, 8))
        ax.grid(axis="x")
        ax.axvline(0, color=INK, lw=1.05, zorder=0)
        ax.hlines(y, rows.lag_h_instant, rows.lag_h_travel, color="#829ba3", lw=1.7)
        ax.scatter(
            rows.lag_h_instant,
            y,
            marker="o",
            s=42,
            linewidth=1.5,
            edgecolors=RUST,
            facecolors="white",
            zorder=2,
            label="Instantaneous sum in loss",
        )
        ax.scatter(
            rows.lag_h_travel,
            y,
            marker="D",
            s=17,
            linewidth=0.4,
            edgecolors="white",
            color=TEAL,
            zorder=3,
            label="Travel included in loss",
        )
    fig.legend(
        *axes[1].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=10.5
    )
    fig.text(
        0.54,
        0.052,
        "Simulated discharge lag after channel routing (hours)",
        ha="center",
        color=GREY,
    )
    write(fig, "timing")


def swapped():
    frame = pd.read_csv(T / "storm_swap_divides.csv", dtype={"gauge": str})
    sites = frame[
        (frame.gauge == "08082700")
        & (frame.method == "layers")
        & (frame.step == 100)
        & ~frame.flip_before
    ]
    a, b = [
        sites[sites.flip_future == reversed_rain]
        .sort_values("elevation_m")
        .set_index("divide")
        for reversed_rain in (False, True)
    ]
    pd.testing.assert_index_equal(a.index, b.index)
    assert len(a) == 23 and (a.nse_gain < 0).sum() == 13
    np.testing.assert_allclose(a.prior_rain_mm, b.prior_rain_mm, rtol=1e-10)
    np.testing.assert_allclose(
        a.weight @ a.future_rain_mm, b.weight @ b.future_rain_mm, rtol=1e-10
    )
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.2, 4.75))
    fig.subplots_adjust(top=0.86, hspace=0.15, bottom=0.17, left=0.15)
    x = np.arange(1, 24)
    for ax, (name, label) in zip(
        axes,
        [("nse", "Local hourly NSE"), ("worst_7d_sse_pct", "Worst week (%)")],
        strict=True,
    ):
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.set_xlim(0.3, 23.7)
        ax.axvspan(12.5, 13.5, color=GRID, alpha=0.55, lw=0)
        ax.vlines(x, a[name], b[name], color="#a0b5bf", lw=1.3)
        ax.scatter(
            x,
            a[name],
            s=35,
            marker="o",
            facecolors="white",
            edgecolors=RUST,
            lw=1.6,
            zorder=3,
            label="Original storm pattern",
        )
        ax.scatter(
            x,
            b[name],
            s=27,
            marker="D",
            facecolors=TEAL,
            edgecolors="white",
            lw=0.5,
            zorder=3,
            label="Pattern reversed during evaluation",
        )
    axes[0].set_ylim(-1.03, 0.73)
    axes[0].set_yticks([-1, -0.5, 0, 0.5])
    axes[0].axhline(0, lw=0.7, color=GREY)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].set_ylim(-2, 102)
    axes[1].set_xticks([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    axes[1].set_xlabel("Divide rank by elevation, from lowest to highest", labelpad=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=10.5
    )
    write(fig, "swapped")


PLOTS = {
    "swapped": swapped,
    "timing": timing,
    "chronology": chronology,
    "response": response,
    "endpoints": matched,
    "millers": millers,
    "checkpoints": checkpoints,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figures", nargs="*")
    for name in parser.parse_args().figures or PLOTS:
        PLOTS[name]()


if __name__ == "__main__":
    main()
