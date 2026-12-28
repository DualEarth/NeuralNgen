"""Show the distributed training signal, validation and spatial evaluation."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data/ngiab"
FIG = BASE / "figures"
INK, TEAL, ORANGE = "#152f47", "#00746f", "#b34b1c"
MUTED, GRID, BAND = "#455f75", "#ccd8df", "#e1f1ef"
# Compact labels for the registered gauges, in USGS ID order.
NAMES = {
    "01350000": "Schoharie, NY",
    "01423000": "W. Br. Delaware, NY",
    "01545600": "Young Womans, PA",
    "01547700": "Marsh, PA",
    "01557500": "Bald Eagle, PA",
    "01638480": "Catoctin, VA",
    "02027000": "Tye, VA",
    "02056900": "Blackwater, VA",
    "02245500": "S. Fork Black, FL",
    "03173000": "Walker, VA",
    "06221400": "Dinwoody, WY",
    "06224000": "Bull Lake, WY",
    "06289000": "Little Bighorn, MT",
    "06919500": "Cedar, MO",
    "07263295": "Maumelle, AR",
    "08196000": "Dry Frio, TX",
    "12041200": "Hoh, WA",
    "12167000": "N. Fork Stillaguamish, WA",
    "14185900": "Quartzville, OR",
    "14216500": "Muddy, WA",
}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(
        FIG / f"{name}.pdf",
        metadata={"CreationDate": None, "Creator": "NeuralNgen"},
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


def training(signals, sources, passes):
    """Count complete window coverage and classify gauges on validation dates."""
    steps = np.arange(1, 15)
    eligible = signals.observed_windows
    counts = signals[[f"pass_{n:02d}" for n in steps]]
    assert signals.divide_id.nunique() == len(counts) == 2888
    assert signals.gauge_id.nunique() == 60
    assert eligible.between(1, 209).all() and counts.le(eligible, axis=0).all().all()
    assert (counts > 0).all().all() and eligible.sum() == 593294
    assert passes.updates.sum() == 2926 and passes.zero_gradient.sum() == 0
    assert passes.divides_without_positive_signal.sum() == 0
    complete = counts.eq(eligible, axis=0).sum().to_numpy()
    assert complete[-1] == 2879 and counts.pass_14.sum() == 593267

    rows = sources.query('pass_count == 14 and period == "validation"')
    assert rows.gauge.nunique() == len(rows) == 60
    skill = rows.nse >= 0.50
    volume = rows.volume_bias_pct.abs() <= 25
    assert (rows.passed == (skill & volume)).all()
    totals = [
        (skill & volume).sum(),
        (skill & ~volume).sum(),
        (~skill & volume).sum(),
        (~skill & ~volume).sum(),
    ]
    assert totals == [18, 18, 8, 16]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.3, 2.82), gridspec_kw={"width_ratios": [1.36, 1]}
    )
    fig.subplots_adjust(wspace=0.52)
    left.set_title("a   Training windows", loc="left", pad=10)
    left.set_axisbelow(True)
    left.grid(axis="y", lw=0.6, color=GRID)
    left.bar(steps, 100 * complete / len(signals), width=0.68, color=TEAL)
    left.set(xticks=steps, yticks=[0, 25, 50, 75, 100], ylim=(0, 103), xlim=(0.3, 14.7))
    left.set_ylabel("Divides with full coverage (%)")
    left.set_xlabel("Training pass")
    right.set_title("b   Source validation", loc="left", pad=10)
    right.set_axisbelow(True)
    right.grid(axis="x", lw=0.6, color=GRID)
    bars = right.barh(
        ["Both criteria", "NSE only", "Volume only", "Neither"],
        totals,
        height=0.54,
        color=[TEAL, MUTED, MUTED, MUTED],
    )
    right.invert_yaxis()
    right.bar_label(bars, padding=4, color=INK, fontweight="bold")
    right.set(xticks=[0, 5, 10, 15, 20], xlim=(0, 21))
    right.set_xlabel("Gauges at pass 14")
    save(fig, "training_coverage")


def reserves(table):
    rows = table[table.period == "test"].sort_values(
        ["nse", "gauge"], ascending=[False, True]
    )
    assert set(rows.gauge) == set(NAMES) and len(rows) == 20
    passes = (rows.nse >= 0.50) & (rows.volume_bias_pct.abs() <= 25)
    assert (passes == rows.passed).all() and passes.sum() == 12
    fig, axes = plt.subplots(
        1, 4, figsize=(10, 5.8), gridspec_kw={"width_ratios": [3.45, 2.15, 2.1, 2.05]}
    )
    fig.subplots_adjust(wspace=0.035, top=0.90, bottom=0.10, left=0.01, right=0.99)
    y = np.arange(len(rows))
    for ax in axes:
        ax.set_ylim(19.6, -0.65)
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(False)
        ax.hlines(
            y + 0.5, 0, 1, transform=ax.get_yaxis_transform(), color=GRID, lw=0.44
        )
    base = axes[0]
    base.set_title("USGS gauge     River or creek", loc="left", pad=9)
    base.set_xlim(0, 1)
    base.set_xticks([])
    for i, g in enumerate(rows.gauge):
        base.text(0, i, g, va="center", fontfamily="DejaVu Sans Mono", fontsize=9.7)
        base.text(0.292, i, NAMES[g], va="center", fontsize=9.7)
    for ax, key, title, origin, k, ticks, bounds in [
        (axes[1], "nse", "Hourly NSE", 0.5, 0.10, [-50, -2, 0, 0.5, 1], (-55, 1)),
        (
            axes[2],
            "volume_bias_pct",
            "Volume bias (%)",
            0,
            25,
            [-50, 0, 50, 200],
            (-70, 225),
        ),
        (
            axes[3],
            "peak_error_pct",
            "Max. flow bias (%)",
            0,
            25,
            [-50, 0, 100, 2000],
            (-85, 2400),
        ),
    ]:

        def f(z, origin=origin, k=k):
            return np.arcsinh((np.asarray(z) - origin) / k)

        lo, hi = f(bounds)
        if key == "nse":
            ax.axvspan(f(0.5), f(1), color=BAND, zorder=-2)
        elif key == "volume_bias_pct":
            ax.axvspan(f(-25), f(25), color=BAND, zorder=-2)
        ax.axvline(f(origin), lw=0.8, color=MUTED, zorder=0)
        for ok, marker, color in [(True, "o", TEAL), (False, "D", ORANGE)]:
            sel = passes.to_numpy() == ok
            ax.scatter(
                f(rows[key][sel]),
                y[sel],
                s=32,
                marker=marker,
                c=color,
                lw=0.5,
                edgecolor="white",
                zorder=2,
            )
        ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.57 * (hi - lo))
        ax.set_xticks(f(ticks), [str(t).replace("-", "−") for t in ticks])
        ax.set_title(title, loc="left", pad=9)
        for i, x in enumerate(rows[key]):
            text = f"{x:.2f}" if key == "nse" else f"{x:+.1f}"
            ax.text(
                0.98,
                i,
                text.replace("-", "−"),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=9.7,
                fontfamily="DejaVu Sans Mono",
            )
    save(fig, "reserve_skill")


def main():
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 10,
                "text.color": INK,
                "axes.labelcolor": MUTED,
                "axes.titlecolor": INK,
                "axes.titleweight": "bold",
                "axes.titlesize": 11.4,
                "axes.labelsize": 10,
                "xtick.labelsize": 9,
                "xtick.color": MUTED,
                "ytick.color": MUTED,
                "ytick.labelsize": 9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.spines.left": False,
                "axes.edgecolor": GRID,
                "pdf.fonttype": 42,
                "xtick.major.size": 2,
                "ytick.major.size": 0,
            }
        )
        training(
            pd.read_csv(DATA / "signal_windows.csv"),
            pd.read_csv(DATA / "sources.csv", dtype={"gauge": str}),
            pd.read_csv(DATA / "passes.csv"),
        )
        reserves(pd.read_csv(DATA / "holdout.csv", dtype={"gauge": str}))


if __name__ == "__main__":
    main()
