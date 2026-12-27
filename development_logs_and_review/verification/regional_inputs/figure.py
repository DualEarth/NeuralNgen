"""Plot the paired error budget and source-only pass 162 storm responses."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from decompose import REPLAY, read
from source_data import HERE, TMP, table

BLUE, GREEN, RED, INK = "#245493", "#12756c", "#a43e2e", "#183347"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8798a1",
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
    }
)
SITES = [
    ("02297310", "B   Horse Creek, Florida", "2012-06-20", "2012-07-06"),
    ("02472000", "C   Leaf River, Mississippi", "2012-08-22", "2012-09-08"),
]


def shift_panel(ax):
    x = table("climate_shifts.csv").query("pass_count==162").set_index("gauge")
    assert (x.validation_nse < x.fit_nse).all()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.003, 3)
    ax.set_ylim(0.01, 12)
    ax.plot([0.01, 3], [0.01, 3], ls="--", color="#7d909d", lw=1.2)
    ax.axhline(1, color="#8f969c", lw=1.1)
    ax.axvline(1, color="#8f969c", lw=1.1)
    for high, color, label in [(True, RED, "Higher RMSE"), (False, BLUE, "Lower RMSE")]:
        z = x[(x.rmse_ratio > 1) == high]
        ax.scatter(
            z.sd_ratio,
            z.rmse_ratio,
            s=45,
            color=color,
            edgecolor="white",
            lw=0.8,
            zorder=4,
        )
        ax.text(
            0.039,
            0.89 if high else 0.43,
            f"{label} at {len(z)} gauges",
            color=color,
            transform=ax.transAxes,
            weight="bold",
        )
    for g, offset in [
        ("02297310", (-80, 3)),
        ("02472000", (-90, -3)),
        ("02361000", (-70, -4)),
        ("11151300", (-14, -22)),
        ("09512280", (13, 0)),
    ]:
        row = x.loc[g]
        ax.annotate(
            g,
            (row.sd_ratio, row.rmse_ratio),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            va="center",
            zorder=5,
            arrowprops={
                "arrowstyle": "-",
                "color": "#6a8290",
                "lw": 0.75,
                "shrinkB": 5,
            },
        )
    ax.annotate(
        "Unchanged NSE",
        (0.075, 0.075),
        xytext=(0.13, 0.043),
        fontsize=9,
        color="#637786",
        arrowprops={"arrowstyle": "-", "color": "#6a8290"},
    )
    ax.set_xticks(
        [0.005, 0.01, 0.03, 0.1, 0.3, 1, 2],
        ["0.005", "0.01", "0.03", "0.1", "0.3", "1", "2"],
    )
    ax.set_yticks(
        [0.01, 0.03, 0.1, 0.3, 1, 3, 10], ["0.01", "0.03", "0.1", "0.3", "1", "3", "10"]
    )
    ax.grid(which="major")
    ax.set_xlabel("Observed flow SD, validation / fitting")
    ax.set_ylabel("Routed RMSE, validation / fitting")
    ax.set_title("A   Hourly NSE fell at all 41 gauges")


def storm(fig, grid, site, available):
    gauge, title, start, stop = site
    station = next(table("sources.csv").query("gauge==@gauge").itertuples())
    x = read(station, 3, "direct").loc[start:stop]
    if available:
        x = x.assign(routed=read(station, 3, "routed").pred)
    rain = fig.add_subplot(grid[0])
    q = fig.add_subplot(grid[1], sharex=rain)
    daily = x.p.resample("D").sum()
    rain.bar(daily.index, daily, width=0.92, align="edge", color="#739fc2", alpha=0.85)
    rain.set_title(f"{title}   {gauge}", fontsize=11)
    rain.set_ylabel("Rain\nmm/d", fontsize=9)
    rain.set_ylim(0, 100)
    rain.set_yticks([0, 80])
    rain.tick_params(axis="x", bottom=False, labelbottom=False)
    rain.spines["bottom"].set_visible(False)
    q.plot(x.index, x.pred, lw=1.6, color=BLUE, label="Before routing")
    if available:
        q.plot(x.index, x.routed, lw=2.1, color=RED, label="After routing")
    q.plot(x.index, x.depth, lw=1.8, color=INK, label="Observed")
    missing = x.depth.isna()
    if missing.any():
        groups = missing.ne(missing.shift()).cumsum()
        for _, segment in x[missing].groupby(groups[missing]):
            q.axvspan(
                segment.index[0],
                segment.index[-1] + pd.Timedelta(hours=1),
                color="#e4e8eb",
                zorder=-1,
            )
            if len(segment) > 48:
                q.text(
                    segment.index[len(segment) // 2],
                    0.83,
                    "Gauge\ngap",
                    ha="center",
                    va="top",
                    transform=q.get_xaxis_transform(),
                    fontsize=8,
                )
    q.grid(axis="y")
    q.set_ylabel("Flow, mm/h", fontsize=9)
    q.set_xlim(x.index[0], x.index[-1])
    q.set_ylim(0, None)
    q.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    q.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    return q


def main():
    available = all((REPLAY / f"e3/{g}.npz").is_file() for g, *_ in SITES)
    fig = plt.figure(figsize=(11.7, 5.9))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 1.13],
        left=0.08,
        right=0.986,
        top=0.93,
        bottom=0.16,
        wspace=0.23,
        hspace=0.48,
    )
    shift_panel(fig.add_subplot(grid[:, 0]))
    for row, site in enumerate(SITES):
        block = grid[row, 1].subgridspec(2, 1, height_ratios=[1, 3], hspace=0.08)
        lower = storm(fig, block, site, available)
    lower.set_xlabel("2012, UTC")
    lower.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=9)
    path = HERE if available else TMP
    fig.savefig(
        path / "source_shift.png", dpi=160, bbox_inches="tight", pad_inches=0.13
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
