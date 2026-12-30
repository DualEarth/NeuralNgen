"""Create the report's figures using the default Matplotlib color cycle and colormaps."""

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, StrMethodFormatter

HERE = Path(__file__).resolve().parent
TABLES = HERE / "results"
OUTPUT = HERE.parent / "runs/owp_progress_build"
SITES = ("12041200", "02027000", "06224000")
WIDTH = 7.02
mpl.rcdefaults()
mpl.rcParams.update(
    {
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
        "font.size": 9.3,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.05,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "path.simplify": False,
    }
)


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def peaks(test):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.95))
    fig.subplots_adjust(left=0.114, right=0.98, bottom=0.185, top=0.96)
    limits = (0.12, 1550)
    ticks = [0.2, 1, 10, 100, 1000]
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_locator(NullLocator())
    ax.plot(limits, limits, "k--", lw=0.8, label="Equal maxima")
    ax.scatter(
        test.observed_max_m3s,
        test.simulated_max_m3s,
        s=26,
        edgecolor="white",
        lw=0.55,
        zorder=3,
    )
    ax.set_xlabel("Observed maximum (m³/s)")
    ax.set_ylabel("Simulated maximum (m³/s)")
    ax.grid(True, which="major", color=".89", linewidth=0.5)
    ax.legend(loc="upper left", frameon=False)
    for g, name, offset in [
        ("08196000", "Dry Frio River", (7, 3)),
        ("06289000", "Little Bighorn River", (-97, 6)),
        ("01350000", "Schoharie Creek", (-40, -32)),
    ]:
        pt = test.loc[g]
        ax.annotate(
            name,
            (pt.observed_max_m3s, pt.simulated_max_m3s),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.7,
            arrowprops={"arrowstyle": "-", "lw": 0.6, "shrinkB": 4}
            if g != "08196000"
            else None,
        )
    save(fig, "maxima")


def hydrograph(gauge, frame):
    d = frame.loc[frame.gauge == gauge].set_index("time_utc").sort_index()
    assert len(d) == 5856 and d.index.is_unique
    peak = d.observed_m3s.idxmax()
    start = peak - pd.Timedelta(days=5)
    end = peak + pd.Timedelta(days=5)
    close = d.loc[start:end]
    assert len(close) == 241
    print(
        gauge,
        "observed",
        peak,
        d.observed_m3s.max(),
        "simulated",
        d.predicted_m3s.idxmax(),
        d.predicted_m3s.max(),
        "at obs peak",
        d.loc[peak].predicted_m3s,
    )
    fig, (top, bot) = plt.subplots(2, 1, figsize=(WIDTH, 3.86))
    fig.subplots_adjust(left=0.097, right=0.978, bottom=0.098, top=0.885, hspace=0.62)
    for ax, series, title in [
        (top, d, "Hourly discharge, October 2023 to May 2024"),
        (bot, close, "Ten days around the highest observed flow"),
    ]:
        ax.plot(series.index, series.observed_m3s, label="USGS", lw=1.12)
        ax.plot(
            series.index, series.predicted_m3s, label="Routed LSTM", ls="--", lw=1.06
        )
        ax.set_ylim(0, 1.1 * max(series.observed_m3s.max(), series.predicted_m3s.max()))
        ax.set_ylabel("Flow (m³/s)")
        ax.set_title(title, loc="left", pad=7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="y", color=".88", lw=0.5)
        ax.tick_params(length=3, pad=4)
    top.set_xlim(d.index[0], d.index[-1] + pd.Timedelta(hours=1))
    top.set_xticks(pd.date_range("2023-10-01", "2024-06-01", freq="MS"))
    top.set_xticklabels(["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"])
    top.legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.01, 1.015),
        borderaxespad=0,
        columnspacing=1.6,
    )
    bot.set_xlim(start, end)
    ticks = pd.date_range(start.ceil("D"), end, freq="2D")
    bot.set_xticks(ticks)
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    save(fig, f"flow_{gauge}")


def basin_maps(gauge, table, site):
    root = Path("/data/ngen/regional") / gauge / "inputs" / f"{gauge}.gpkg"
    polys = gpd.read_file(root, layer="divides").set_index(
        "divide_id", verify_integrity=True
    )
    crs = polys.estimate_utm_crs()
    polys = polys.to_crs(crs)
    points = gpd.points_from_xy([site.longitude], [site.latitude], crs=4326).to_crs(crs)
    point = points[0]
    assert polys.union_all().covers(point)
    assert set(polys.index) == set(table.divide_id)
    polys = polys.join(
        table.set_index("divide_id"), validate="one_to_one", rsuffix="_report"
    )
    assert np.allclose(polys.areasqkm, polys.area_sqkm, rtol=1e-6)
    minx, miny, maxx, maxy = polys.total_bounds
    dx, dy = maxx - minx, maxy - miny
    centerx, centery = (minx + maxx) * 0.5, (miny + maxy) * 0.5
    fig = plt.figure(figsize=(WIDTH, 2.54))
    for i, (field, title, cmap) in enumerate(
        [
            ("elev_mean", "Elevation (m)", "YlGn"),
            ("precip_mm", "Precipitation (mm)", "Blues"),
            ("local_runoff_mm", "Local runoff (mm)", "viridis"),
        ]
    ):
        left = i / 3
        ax = fig.add_axes([left + 0.007, 0.244, 0.319, 0.635])
        # Preserve the same scale and local UTM grid across all three panels.
        lo, hi = polys[field].min(), polys[field].max()
        magnitude = 10 ** np.floor(np.log10(hi - lo))
        step = max(1, magnitude / 10)
        low = np.floor(lo / step) * step
        high = np.ceil(hi / step) * step
        norm = mpl.colors.Normalize(low, high)
        polys.plot(
            column=field, cmap=cmap, norm=norm, edgecolor="black", linewidth=0.26, ax=ax
        )
        ax.scatter(
            point.x,
            point.y,
            marker="^",
            s=38,
            c="black",
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
        )
        ax.set_xlim(centerx - dx * 0.545, centerx + dx * 0.545)
        ax.set_ylim(centery - dy * 0.545, centery + dy * 0.545)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        fig.text(left + 1 / 6, 0.948, title, ha="center", va="center", fontsize=9.8)
        barax = fig.add_axes([left + 0.043, 0.156, 0.248, 0.036])
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(
            sm, cax=barax, orientation="horizontal", ticks=[low, (low + high) / 2, high]
        )
        cb.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        cb.ax.tick_params(labelsize=8.4, length=2.6, pad=3)
        cb.outline.set_linewidth(0.45)
    save(fig, f"maps_{gauge}")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def read(name):
        return pd.read_csv(TABLES / f"{name}.csv", dtype={"gauge": str})

    stations = read("stations").set_index("gauge")
    data = read("catchment_maps")
    scores = read("gauge_scores")
    ts = read("hydrographs")
    ts["time_utc"] = pd.to_datetime(ts.time_utc)
    peaks(scores.query("period=='test'").set_index("gauge"))
    for g in SITES:
        hydrograph(g, ts)
        basin_maps(g, data[data.gauge == g], stations.loc[g])
