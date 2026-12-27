"""Plot matched, routed in-sample scores from routed_gauges.csv."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
STATIONS = {
    "11451100": "North Fork Cache Creek",
    "11468500": "Noyo River",
    "11176400": "Arroyo Valle",
    "01137500": "Ammonoosuc River",
    "01170100": "Green River",
    "09492400": "East Fork White River",
    "11143200": "Carmel at Robles Del Rio",
    "11143250": "Carmel near Carmel",
    "11098000": "Arroyo Seco near Pasadena",
    "11159200": "Corralitos Creek",
    "11120000": "Atascadero Creek",
    "11111500": "Sespe Creek",
}
INK, GRAY, RULE, GOAL = "#182b40", "#506174", "#dae2e8", "#2c716e"
MARKERS = [
    {"marker": "s", "ms": 5, "mfc": "white", "mec": "#5b6775", "mew": 1.2},
    {"marker": "o", "ms": 6.4, "mfc": "#0065ad", "mec": "white", "mew": 0.65},
    {"marker": "o", "ms": 6.4, "mfc": "#c6560c", "mec": "white", "mew": 0.65},
]


def select(data, tag, seed, epoch):
    match = (data.tag == tag) & (data.seed == seed) & (data.epoch == epoch)
    rows = data[match & (data.years == 1) & (data.offset == 0)]
    if len(rows) != 12 or set(rows.gauge) != set(STATIONS):
        raise ValueError(
            f"Need 12 distinct stations for {tag}, seed {seed}, epoch {epoch}"
        )
    rows = rows.set_index("gauge").loc[list(STATIONS)]
    if list(rows.panel) != ["mixed"] * 6 + ["coast"] * 6:
        raise ValueError("Gauge assignments changed")
    if (
        not np.isfinite(rows[["nse", "bias", "hours"]]).all().all()
        or (rows.hours <= 0).any()
    ):
        raise ValueError("Invalid score or coverage")
    if rows.model.isna().any() or rows.groupby("panel").model.nunique().max() != 1:
        raise ValueError("Expected one frozen model within each panel")
    if rows.model.nunique() != (2 if tag == "v9" else 1):
        raise ValueError(
            f"Unexpected number of model fingerprints for {tag}, seed {seed}"
        )
    return rows


def metric_axis(ax, values, y, bias):
    # Keep the decision region linear. Expand the scale for large errors.
    if bias:
        target, pivot = 25, 25
        upper = max(32, values.max())
        log_tail = upper > 40
        ticks = [0, 5, 10, 15, 20, 25, 50, 100, 200, 500, 1000]
        limits = (-1.2, upper * 1.22)
    else:
        target, pivot = 0.5, 1
        lower = min(0, values.min())
        log_tail = lower < -1
        ticks = (
            [-100, -50, -20, -10, -5, -2, -1, -0.5, 0, 0.5, 1]
            if log_tail
            else np.arange(-1, 1.01, 0.25)
        )
        limits = (min(lower - 0.06, lower * 1.18), 1.04)
    if log_tail:
        ax.set_xscale("symlog", linthresh=pivot, linscale=1.35)
    ticks = [v for v in ticks if limits[0] <= v <= limits[1]]
    labels = [
        (str(v) if bias or v < -1 else f"{v:.2f}").replace("-", "−") for v in ticks
    ]
    ax.set_xticks(ticks, labels)
    ax.set_xlim(limits)
    ax.set_ylim(y[-1] + 0.5, -0.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", which="both", length=0, labelsize=9, pad=7, colors=GRAY)
    ax.axvspan(0 if bias else target, target if bias else 1, color="#edf7f5", lw=0)
    for tick, text in zip(ticks, ax.get_xticklabels()):
        if tick == target:
            text.set(color=GOAL, weight="bold")
            ax.axvline(tick, lw=1, ls=(0, (3, 3)), color=GOAL)
        else:
            ax.axvline(tick, lw=0.6, color=RULE)
    for row in y:
        ax.axhline(row + 0.5, color=RULE, lw=0.5)
    for seed, dy in ((1, -0.18), (2, 0.18)):
        ax.plot([values[0], values[seed]], [y, y + dy], lw=0.85, color="#a6b5c1")
    for series, dy, style in zip(values, (0, -0.18, 0.18), MARKERS):
        ax.plot(series, y + dy, ls="", zorder=4, **style)
        for value, row in zip(series, y + dy):
            if (bias and value >= 50) or (not bias and value < -0.5):
                text = f"{value:.1f}%" if bias else f"{value:.2f}"
                ax.annotate(
                    text.replace("-", "−"),
                    (value, row),
                    fontsize=8.5,
                    color=INK,
                    xytext=(-7 if bias else 7, 0),
                    textcoords="offset points",
                    ha="right" if bias else "left",
                    va="center",
                    zorder=5,
                    bbox={"fc": "white", "ec": "none", "pad": 0.6},
                )
    return log_tail


def plot(frames, separate):
    fig = Figure(figsize=(12, 7.2), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    top, bottom = 0.753, 0.102
    x1, x2, width = 0.320, 0.665, 0.31
    y = np.r_[np.arange(6), np.arange(6) + 7.2]
    axes = [fig.add_axes([x, bottom, width, top - bottom]) for x in (x1, x2)]
    nse = np.stack([f.nse for f in frames])
    bias = abs(np.stack([f.bias for f in frames]))
    log_nse = metric_axis(axes[0], nse, y, False)
    log_bias = metric_axis(axes[1], bias, y, True)
    fig.text(
        0.025,
        0.94,
        "Routed hourly training fit at 12 USGS gauges",
        size=17,
        weight="bold",
        color=INK,
    )
    description = (
        "Version 9 uses separate weights for each panel. Each new fit shares weights across all 12 gauges."
        if separate
        else "Each fit shares one set of weights across all 12 gauges."
    )
    fig.text(0.025, 0.898, description, size=10.5, color=GRAY)
    passed = ((nse >= 0.5) & (bias <= 25)).sum(axis=1)
    names = ["Version 9, epoch 3, seed 101", "New fit, seed 101", "New fit, seed 902"]
    for x, label, count, style in zip((0.032, 0.405, 0.73), names, passed, MARKERS):
        fig.add_artist(Line2D([x], [0.849], transform=fig.transFigure, **style))
        fig.text(
            x + 0.013,
            0.849,
            f"{label}   ·   {count}/12 pass",
            size=10,
            color=INK,
            va="center",
        )
    for x, title in [(x1, "Hourly NSE  ≥ 0.50"), (x2, "Absolute volume bias  ≤ 25%")]:
        fig.text(x, 0.785, title, size=11, weight="bold", color=INK)

    def height(row):
        return top - (row + 0.5) * (top - bottom) / (y[-1] + 1)

    for yp, group in [
        (0.785, "Mixed  ·  2009–10"),
        (height(6.1), "Coastal  ·  2018–19"),
    ]:
        fig.text(0.025, yp, group, size=10.5, weight="bold", color=INK)
        fig.add_artist(
            Line2D(
                [0.025, 0.975],
                [yp - 0.016] * 2,
                transform=fig.transFigure,
                lw=0.85,
                color="#acbcc8",
            )
        )
    for (station, place), row in zip(STATIONS.items(), y):
        fig.text(
            0.025,
            height(row),
            station,
            family="DejaVu Sans Mono",
            size=9.2,
            va="center",
            color=GRAY,
        )
        fig.text(0.102, height(row), place, size=9.6, va="center", color=INK)
    note = (
        "Shading marks each passing range. Both thresholds must be met over 52 weeks."
    )
    if log_bias:
        note += " Bias uses a log scale above 25%."
    if log_nse:
        note += " NSE uses a log scale below −1."
    fig.text(0.025, 0.018, note, size=9.2, color=GRAY)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Shared candidate tag, for example both_delay")
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--baseline", choices=("both_v9", "v9"), default="both_v9")
    args = parser.parse_args()
    data = pd.read_csv(HERE / "routed_gauges.csv", dtype={"gauge": str})
    frames = [select(data, args.baseline, 101, 3)]
    for seed in (101, 902):
        frame = select(data, args.tag, seed, args.epoch)
        np.testing.assert_array_equal(frame.hours, frames[0].hours)
        frames.append(frame)
    if frames[1].model.iloc[0] == frames[2].model.iloc[0]:
        raise ValueError("Both seeds point to the same candidate checkpoint")
    fig = plot(frames, args.baseline == "v9")
    description = f"{args.baseline} epoch 3 seed 101 and {args.tag} epoch {args.epoch} seeds 101, 902"
    fig.savefig(HERE / "comparison.png", metadata={"Description": description})
    print(description)


if __name__ == "__main__":
    main()
