"""Plot v11 gauge scores from the bundled WY2013 transfer table.

Run python manuscript/plot_transfer.py to regenerate the figure offline.
Use --refresh to rebuild the table from the archived evaluation in this
repository, or --check to compare the bundled values against that archive.
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parent
ARCHIVE = (
    BASE.parent
    / "development_logs_and_review/verification/regional_v11_result/v10_v11_paired.csv"
)
TABLE = BASE / "data/transfer.csv"
FIGURE = BASE / "figures/transfer.pdf"
NAVY, TEAL = "#162f48", "#00817e"
GRAY, GRID, SHADE = "#53687a", "#dfe5e7", "#d7efeb"

COLUMNS = [
    "usgs_id",
    "start",
    "stop_exclusive",
    "valid_hours",
    "nse_v10",
    "nse_v11",
    "bias_pct_v10",
    "bias_pct_v11",
    "passed_v10",
    "passed_v11",
]


def read(path):
    return pd.read_csv(path, dtype={"usgs_id": str}, float_precision="round_trip")


def validate(df):
    if (
        len(df) != 26
        or df.usgs_id.nunique() != 26
        or not df.usgs_id.str.fullmatch(r"[0-9]{8}").all()
    ):
        raise ValueError("Expected 26 distinct USGS gauges")
    if not (
        df.start.eq("2012-10-01")
        & df.stop_exclusive.eq("2013-10-01")
        & df.valid_hours.between(2, 8760)
    ).all():
        raise ValueError("Expected paired water year 2013 records")
    for key in ("v10", "v11"):
        nse = df[f"nse_{key}"]
        bias = df[f"bias_pct_{key}"]
        if not np.isfinite([nse, bias]).all() or nse.gt(1).any():
            raise ValueError(f"Invalid {key} discharge metrics")
        passed = (nse >= 0.5) & (bias.abs() <= 25)
        if not passed.equals(df[f"passed_{key}"]):
            raise ValueError(f"Inconsistent {key} joint pass flags")


def load(*, refresh=False, check=False):
    if refresh or check:
        source = read(ARCHIVE)
        paired = (
            source.loc[source.period.eq("test"), COLUMNS]
            .sort_values("usgs_id")
            .reset_index(drop=True)
        )
        validate(paired)
        if refresh:
            paired.to_csv(TABLE, index=False)
    scores = read(TABLE)
    validate(scores)
    if refresh or check:
        pd.testing.assert_frame_equal(scores, paired, check_exact=True)
        print("All 26 stations match the archived test rows exactly.")
    return scores.sort_values(["nse_v11", "usgs_id"], ascending=[False, True])


def panel(ax, y, values, title, ticks, limits, center, scale, thresholds):
    # Coordinates remain in their original units. Both nonlinear axes are
    # monotone with the greatest detail near the values used for assessment.
    low, high = limits
    if values.min() < low or values.max() > high:
        raise ValueError(f"Figure limits would truncate {title}")
    ax.set_xscale(
        "function",
        functions=(
            lambda t: np.arcsinh((t - center) / scale),
            lambda t: center + scale * np.sinh(t),
        ),
    )
    ax.set_xlim(low, high)
    ax.set_ylim(len(y) - 0.4, -0.6)
    ax.axvspan(
        thresholds[0],
        thresholds[-1] if len(thresholds) > 1 else high,
        color=SHADE,
        lw=0,
        zorder=0,
    )
    ax.set_title(title, loc="left", size=9.3, pad=6, weight="bold")
    ax.set_xticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks], fontsize=7.5)
    ax.tick_params(axis="x", size=2, pad=3)
    ax.tick_params(axis="y", size=0, pad=6)
    ax.grid(axis="x", color=GRID, lw=0.55)
    ax.axvline(0, color="#96a7b3", lw=0.7, zorder=1)
    for bound in thresholds:
        ax.axvline(bound, color=TEAL, lw=0.85, ls=(0, (3, 2)), zorder=1)
    ax.hlines(y, low, high, color="#e0e6e8", lw=0.45, zorder=0.4)
    ax.scatter(values, y, s=21, color=TEAL, edgecolors="white", linewidth=0.4, zorder=3)


def plot(df):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "text.color": NAVY,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#a2b0b9",
            "axes.titlecolor": NAVY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.93), sharey=True)
    fig.subplots_adjust(left=0.108, right=0.977, top=0.924, bottom=0.126, wspace=0.085)
    y = np.arange(len(df))
    panel(
        a,
        y,
        df.nse_v11,
        "a   Hourly NSE",
        [-25, -5, -1, 0, 0.3, 0.5, 0.7],
        (-31, 0.76),
        0.5,
        0.1,
        (0.5,),
    )
    panel(
        b,
        y,
        df.bias_pct_v11,
        "b   Signed volume bias (%)",
        [-100, -25, 0, 25, 100, 400],
        (-125, 450),
        0,
        25,
        (-25, 25),
    )
    a.set_yticks(y, df.usgs_id, fontsize=7.25)
    for label, passed in zip(a.get_yticklabels(), df.passed_v11, strict=True):
        if passed:
            label.set_weight("bold")
            label.set_color(TEAL)
    a.text(
        -0.035,
        1.027,
        "USGS ID",
        transform=a.transAxes,
        weight="bold",
        fontsize=7.5,
        ha="right",
    )
    handles = [
        Line2D(
            [], [], ls="", marker="o", ms=4.6, mfc=TEAL, mec=TEAL, label="Gauge score"
        ),
        Patch(fc=SHADE, ec=TEAL, lw=0.6, label="Target range"),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.082, 0.002),
        ncol=2,
        handlelength=1.25,
        handletextpad=0.45,
        columnspacing=1.5,
        fontsize=7.9,
    )
    fig.text(
        0.975,
        0.037,
        "Bold IDs meet both targets",
        ha="right",
        va="center",
        color=TEAL,
        fontsize=7.7,
        weight="bold",
    )
    fig.savefig(
        FIGURE,
        metadata={
            "CreationDate": None,
            "Title": "Hourly streamflow scores at 26 withheld gauges in water year 2013",
        },
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild the bundled table from the paired archive",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the bundled table against the archive",
    )
    args = parser.parse_args()
    data = load(refresh=args.refresh, check=args.check)
    plot(data)
    print(f"WY2013 joint passes in v11: {data.passed_v11.sum()} of {len(data)}")


if __name__ == "__main__":
    main()
