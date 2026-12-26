"""Render paired training hydrographs from the compact archive."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
TABLE = HERE / "responses.csv"


def extract(data):
    rows = []
    for name, gauge in [("mixed", "09492400"), ("coast", "11120000")]:
        baseline = data / f"routed/{name}-1-0-101-both_v9"
        ordered = pd.read_csv(baseline / "scores.csv", dtype={"gauge": str})
        ids = ordered.loc[ordered.epoch == 3, "gauge"].tolist()
        i = ids.index(gauge)
        faster = data / f"routed/{name}-1-0-101-both_cross_delay"
        assert (
            ids
            == pd.read_csv(faster / "scores.csv", dtype={"gauge": str}).gauge.tolist()
        )
        with np.load(baseline / "replay_003.npz") as ref, np.load(
            data / f"response_101/refined/{name}.npz"
        ) as final, np.load(faster / "replay_000.npz") as fast:
            assert ids == final["gauge"].tolist()
            np.testing.assert_allclose(ref["y"], final["y"], equal_nan=True)
            np.testing.assert_allclose(fast["y"], final["y"], equal_nan=True)
            series = pd.DataFrame(
                {
                    "observed": final["y"][i],
                    "version9": ref["q"][i],
                    "refined": final["q"][i],
                    "faster": fast["q"][i],
                },
                index=pd.DatetimeIndex(final["time"], name="utc"),
            )
        series.loc[series.observed.isna(), :] = np.nan
        if name == "mixed":
            valid = series.observed.resample("D").count()
            output = series.resample("D").mean()
            output["hours"] = valid
        else:
            peak = series.observed.idxmax()
            output = series.loc[
                peak - pd.Timedelta(hours=18) : peak + pd.Timedelta(hours=18)
            ].copy()
            output["hours"] = output.observed.notna().astype(int)
        rows.append(output.assign(gauge=gauge))
    pd.concat(rows).to_csv(TABLE, float_format="%.10g")


def peaks(data):
    """Check observed and routed maxima over the same finite hours."""
    d = data / "routed"
    summary = []
    for seed in (101, 902):
        for panel in ("mixed", "coast"):
            for tag in ("both_twice_delay", "both_cross_delay"):
                folder = d / f"{panel}-1-0-{seed}-{tag}"
                f = pd.read_csv(folder / "scores.csv", dtype={"gauge": str})
                with np.load(folder / "replay_000.npz") as z:
                    y, q = z["y"], z["q"]
                    if tag == "both_twice_delay":
                        base = y
                        ids = f.gauge.tolist()
                    assert f.gauge.tolist() == ids
                    np.testing.assert_array_equal(y, base)
                    for i, row in f.iterrows():
                        valid = np.isfinite(y[i])
                        ix = np.flatnonzero(valid)
                        obs = y[i, ix]
                        sim = q[i, ix]
                        observed_hour = ix[obs.argmax()]
                        simulated_hour = ix[sim.argmax()]
                        nse = 1.0 - np.square(obs - sim).mean() / obs.var()
                        np.testing.assert_allclose(nse, row.nse)
                        summary.append(
                            {
                                "panel": panel,
                                "seed": seed,
                                "tag": tag,
                                "gauge": row.gauge,
                                "nse": nse,
                                "bias_pct": row.bias,
                                "valid": valid.sum(),
                                "observed_peak_mm_h": obs.max(),
                                "sim_peak_mm_h": sim.max(),
                                "at_observed_peak_mm_h": q[i, observed_hour],
                                "peak_error_pct": 100 * (sim.max() / obs.max() - 1.0),
                                "first_peak_offset_h": simulated_hour - observed_hour,
                            }
                        )
    pd.DataFrame(summary).to_csv(HERE / "peaks.csv", index=False, float_format="%.9g")


def render():
    frame = pd.read_csv(TABLE, dtype={"gauge": str}, parse_dates=["utc"])
    fig, panels = plt.subplots(2, 1, figsize=(11, 7.4))
    fig.subplots_adjust(left=0.09, right=0.955, bottom=0.115, top=0.8, hspace=0.58)
    ink = "#192c41"
    styles = [
        ("observed", "Observed", ink, 2.4, "-"),
        ("version9", "Version 9, epoch 3", "#c0560e", 1.6, "--"),
        ("refined", "Standard refinement", "#007f84", 1.8, "-"),
        ("faster", "5× output rate in first stage", "#7c449c", 1.5, "-."),
    ]
    fig.text(
        0.04,
        0.941,
        "A seasonal rise and a short flood test different parts of the fit",
        color=ink,
        weight="bold",
        fontsize=17,
    )
    handles = [
        Line2D([], [], label=name, color=color, lw=lw, ls=ls)
        for _, name, color, lw, ls in styles
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        ncol=4,
        bbox_to_anchor=(0.03, 0.917),
        fontsize=10,
        labelcolor=ink,
    )
    for ax, gauge, title in zip(
        panels,
        ["09492400", "11120000"],
        [
            "East Fork White River   /   09492400     •     Daily means, Oct 2009 to Sep 2010",
            "Atascadero Creek   /   11120000     •     Hourly discharge depth, Feb 2019",
        ],
    ):
        part = frame[frame.gauge == gauge]
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", color=ink, pad=12)
        for col, _, color, lw, ls in styles:
            ax.plot(part.utc, part[col], color=color, lw=lw, ls=ls)
        ax.set_xlim(part.utc.min(), part.utc.max())
        ax.set_ylim(bottom=0)
        ax.set_ylabel("mm/h", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d6e1ec", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#52637a", length=0, pad=6, labelsize=9)
    panels[0].xaxis.set_major_locator(mdates.MonthLocator())
    panels[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    panels[1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    panels[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    panels[1].set_ylim(0, 10.8)
    for col, offset, color in [
        ("observed", 0.12, ink),
        ("refined", -0.32, "#007f84"),
        ("faster", 0.35, "#7c449c"),
    ]:
        r = part.loc[part[col].idxmax()]
        panels[1].annotate(
            f"{r[col]:.2f} mm/h",
            xy=(r.utc, r[col]),
            xytext=(r.utc + pd.Timedelta(hours=4), r[col] + offset),
            color=color,
            weight="bold",
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1},
        )
    fig.text(
        0.04,
        0.018,
        "Seed 101. All models use the full channel solver. Gaps indicate missing observations. Times are UTC.",
        color="#52637a",
        fontsize=9.5,
    )
    fig.savefig(HERE / "responses.png", dpi=164)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
        peaks(args.extract)
    render()
