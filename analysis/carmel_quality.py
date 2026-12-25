"""Reproduce figures and paired-hour diagnostics for the frozen Carmel experiment.

From the repository root, run
    runs/carmel/prep-env/bin/python analysis/carmel_quality.py
Reads /data/ngen/carmel and runs/carmel/fit and writes the report in
development_logs_and_review/verification/carmel. No training or network access is needed.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("/data/ngen/carmel")
SITES = {
    "nex-3326496": ("Robles Del Rio", "11143200"),
    "wb-3326500": ("Near Carmel", "11143250"),
}
START, END = pd.Timestamp("2023-10-01"), pd.Timestamp("2024-06-01")
EVENT = pd.Timestamp("2024-02-03"), pd.Timestamp("2024-02-08")
MILLION_M3 = 3600 / 1e6  # Convert hourly mean flow in m³/s to million m³.
MODELS = ("regional", "monthly", "selected")


def read_cases(root, data_dir=DATA):
    """Require the same hourly clock, gauge assignments and valid hours for both models."""
    run = root / "fit"
    study = json.loads((run / "study.json").read_text())
    best = json.loads((run / "best.json").read_text())
    if (
        study["case_signature"]
        != "2cbb6586a9aa39cc8c7398866f035bd61f8d1773e39c1b8c203c5c97c386bbd2"
        or best["epoch"] != 1
        or pd.Timestamp(study["test_start"]) != START
        or pd.Timestamp(study["train_start"]) != pd.Timestamp("2018-10-01")
        or pd.Timestamp(study["validation_start"]) != pd.Timestamp("2022-10-01")
    ):
        raise ValueError("Expected the original Carmel epoch 1 trial and test dates")
    observations = pd.read_csv(data_dir / "observations.csv")
    observations["time"] = pd.to_datetime(observations.time, utc=True).dt.tz_localize(
        None
    )
    obs = observations.pivot(
        index="time", columns="location_id", values="discharge_m3s"
    )
    train = obs.loc[
        (obs.index >= pd.Timestamp(study["train_start"]))
        & (obs.index < pd.Timestamp(study["validation_start"]))
    ]
    # Each month's constant is estimated once per gauge on the four fitting years.
    climatology = train.groupby(train.index.month).mean()
    clock = pd.date_range(START, END, freq="h", inclusive="left")
    frames = {}
    if set(obs.columns) != set(SITES) or not obs.index[obs.index >= START].equals(
        clock
    ):
        raise ValueError("Unexpected stations or observation clock")
    for site in SITES:
        frames[site] = pd.DataFrame(
            {
                "observed": obs.loc[clock, site],
                "monthly": clock.month.map(climatology[site]),
            },
            index=clock,
        )
    for name, folder in [("regional", "test-parent"), ("selected", "test-selected")]:
        rows = pd.read_csv(run / folder / "predictions.csv", parse_dates=["time"])
        data = rows.set_index(["location_id", "time"]).sort_index()
        expected = pd.MultiIndex.from_product([list(SITES), clock])
        if not data.index.equals(expected):
            raise ValueError(f"Missing, duplicate or unexpected rows in {name}")
        for site, frame in frames.items():
            part = data.loc[site]
            np.testing.assert_allclose(
                frame.observed,
                part.observed_m3s,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            frame[name] = part.predicted_m3s
    for f in frames.values():
        if not np.isfinite(f[list(MODELS)]).all().all() or np.isinf(f.observed).any():
            raise ValueError("Nonfinite predictions or invalid observations")
        if (f[["regional", "selected", "observed"]] <= 0).any().any():
            raise ValueError(
                "The logarithmic figures require strictly positive measured and simulated flow"
            )
    return frames


def scores(data, model):
    """All terms use the same pairs. Recompute the observed mean for every subset."""
    pairs = data[["observed", model]].dropna(subset=["observed"])
    obs, pred = pairs.to_numpy().T
    if (
        not len(pairs)
        or not np.isfinite(pred).all()
        or obs.std() == 0
        or obs.mean() <= 0
    ):
        raise ValueError("Need variable observed flow and complete predictions")
    error = pred - obs
    r = np.corrcoef(obs, pred)[0, 1] if pred.std() > 0 else np.nan
    alpha, beta = pred.std() / obs.std(), pred.mean() / obs.mean()
    return {
        "hours": len(obs),
        "nse": 1 - np.mean(error**2) / obs.var(),
        "rmse_m3s": np.sqrt(np.mean(error**2)),
        "mae_m3s": np.abs(error).mean(),
        "correlation": r,
        "sd_ratio": alpha,
        "kge": 1 - np.linalg.norm([r - 1, alpha - 1, beta - 1]),
        "bias_pct": 100 * (beta - 1),
        "under_pct": 100 * np.mean(error < 0),
        "observed_million_m3": obs.sum() * MILLION_M3,
        "modeled_million_m3": pred.sum() * MILLION_M3,
        "observed_median_m3s": np.median(obs),
        "modeled_median_m3s": np.median(pred),
    }


def peak(event, model):
    """Only time complete events with a unique peak in each series."""
    key = event[["observed", model]]
    if (
        not key.index.equals(pd.date_range(*EVENT, freq="h", inclusive="left"))
        or key.isna().any().any()
    ):
        raise ValueError("Incomplete event record")
    if not key.eq(key.max()).sum().eq(1).all():
        raise ValueError("Ambiguous peak timing")
    ot, pt = key.idxmax()
    o, p = key.max()
    return {
        "observed_utc": ot,
        "modeled_utc": pt,
        "observed_m3s": o,
        "modeled_m3s": p,
        "lag_hours": (pt - ot) / pd.Timedelta(hours=1),
        "peak_bias_pct": 100 * (p / o - 1),
    }


def diagnostics(frames):
    same = pd.concat([f.observed for f in frames.values()], axis=1).notna().all(axis=1)
    rows, peaks, months = [], [], []
    for site, f in frames.items():
        gauge = SITES[site][1]
        event = (f.index >= EVENT[0]) & (f.index < EVENT[1])
        sets = {
            "test": f,
            "outside_feb_3_7": f.loc[~event],
            "feb_3_7": f.loc[event],
            "mar_may": f.loc["2024-03":],
            "both_gauges": f.loc[same],
        }
        for span, part in sets.items():
            for model in MODELS:
                rows.append(
                    dict(gauge=gauge, period=span, model=model, **scores(part, model))
                )
        for model in ("regional", "selected"):
            peaks.append(dict(gauge=gauge, model=model, **peak(f.loc[event], model)))
        for month, m in f.groupby(pd.Grouper(freq="MS")):
            paired = m.dropna(subset=["observed"])
            months.append(
                dict(
                    gauge=gauge,
                    month=month.strftime("%Y-%m"),
                    hours=len(m),
                    valid=len(paired),
                    **{
                        f"{k}_million_m3": v
                        for k, v in (paired.sum(min_count=1) * MILLION_M3).items()
                    },
                )
            )
    return (
        pd.DataFrame(rows).set_index(["gauge", "period", "model"]),
        pd.DataFrame(peaks).set_index(["gauge", "model"]),
        pd.DataFrame(months),
    )


def sensitivity(frames):
    """Leave out nested windows around the highest observed hour, after model selection."""
    rows = []
    for site, f in frames.items():
        peak_day = f.observed.idxmax().normalize()
        deviations = (f.observed - f.observed.mean()) ** 2
        for days in (1, 3, 5, 7, 9):
            start = peak_day - pd.Timedelta(days=days // 2)
            end = start + pd.Timedelta(days=days)
            remove = (f.index >= start) & (f.index < end)
            rest = f.loc[~remove]
            model = scores(rest, "selected")
            rows.append(
                {
                    "gauge": SITES[site][1],
                    "days_removed": days,
                    "start_utc": start,
                    "end_exclusive_utc": end,
                    "remaining_hours": model["hours"],
                    "removed_pct_squared_deviations": 100
                    * deviations[remove].sum()
                    / deviations.sum(),
                    "nse_selected": model["nse"],
                    "nse_monthly": scores(rest, "monthly")["nse"],
                }
            )
    return pd.DataFrame(rows)


def verify_scores(root, summary):
    for model, folder in [("regional", "test-parent"), ("selected", "test-selected")]:
        saved = pd.read_csv(root / "fit" / folder / "metrics.csv").set_index(
            "location_id"
        )
        for site, (_, gauge) in SITES.items():
            result = summary.loc[(gauge, "test", model)]
            np.testing.assert_allclose(
                result[["hours", "nse", "rmse_m3s", "bias_pct"]].to_numpy(float),
                saved.loc[
                    site, ["valid", "nse", "rmse_m3s", "volume_bias_pct"]
                ].to_numpy(float),
                atol=1e-10,
                rtol=1e-10,
            )


def local_totals(root, frames):
    """Compare generated and routed volumes across the full clock before masking gaps."""
    rows = []
    for model, folder in [("regional", "test-parent"), ("selected", "test-selected")]:
        divides = pd.read_csv(root / "fit" / folder / "divides.csv").set_index(
            "divide_id", verify_integrity=True
        )
        if (
            len(divides) != 75
            or not divides.hours.eq((END - START) / pd.Timedelta(hours=1)).all()
        ):
            raise ValueError("Expected all 75 divides for the full test period")
        np.testing.assert_allclose(
            divides.local_runoff_m3, divides.local_runoff_mm * divides.area_km2 * 1000
        )
        for site, f in frames.items():
            d = (
                divides
                if site == "wb-3326500"
                else divides[divides.first_downstream_gauge == site]
            )
            if len(d) != (75 if site == "wb-3326500" else 61):
                raise ValueError(f"Unexpected contributing divides at {site}")
            area = d.area_km2.sum()
            rows.append(
                {
                    "gauge": SITES[site][1],
                    "model": model,
                    "divides": len(d),
                    "area_km2": area,
                    "precipitation_mm": np.average(
                        d.precipitation_mm, weights=d.area_km2
                    ),
                    "runoff_mm": np.average(d.local_runoff_mm, weights=d.area_km2),
                    "generated_million_m3": d.local_runoff_m3.sum() / 1e6,
                    "routed_million_m3": f[model].sum() * MILLION_M3,
                }
            )
        if model == "regional":
            parent = divides
        else:
            parent = parent.loc[divides.index]
            np.testing.assert_allclose(
                parent[["precipitation_mm", "area_km2"]],
                divides[["precipitation_mm", "area_km2"]],
            )
            divides["regional_mm"] = parent.local_runoff_mm
    return pd.DataFrame(rows).set_index(["gauge", "model"]), divides


# Shared style for the four landscape figures.
INK, MUTED, RULE = "#132F40", "#506575", "#D4DFE4"
OBS, FIT, REG = "#055A71", "#CB511D", "#837A98"
LINE = {
    "observed": (OBS, "-", "USGS observed"),
    "selected": (FIT, "-", "Fine-tuned"),
    "regional": (REG, "--", "Regional"),
}


def page(number, subject, title, subtitle):
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    fig.text(
        0.056,
        0.938,
        "CARMEL RIVER     /     " + subject.upper(),
        size=10,
        weight="bold",
        color=OBS,
    )
    fig.text(
        0.945,
        0.938,
        f"NEURALNGEN      FIG. {number} / 4" if number else "NEURALNGEN      SUMMARY",
        ha="right",
        size=9,
        weight="bold",
        color=MUTED,
    )
    fig.text(0.054, 0.86, title, size=23, weight="bold", color=INK)
    fig.text(0.056, 0.815, subtitle, size=11.5, color=MUTED)
    return fig


def footer(fig, text):
    fig.add_artist(plt.Line2D([0.056, 0.945], [0.074, 0.074], lw=0.9, color=RULE))
    fig.text(0.056, 0.03, text, color=MUTED, size=9.6)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5, colors=MUTED, pad=6)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=0.75)
    return ax


def legend(fig):
    handles = [
        plt.Line2D([0], [0], color=c, lw=2.2, ls=ls, label=name)
        for c, ls, name in LINE.values()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.055, 0.757),
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        borderaxespad=0,
        handlelength=2.6,
        columnspacing=2.4,
    )


def traces(fig, frames, summary, peaks, storm):
    from matplotlib import dates

    legend(fig)
    fig.text(
        0.94,
        0.757,
        "Hourly flow in m³/s   ·   " + ("UTC" if storm else "log scale"),
        ha="right",
        va="center",
        size=10,
        color=MUTED,
    )
    for (site, data), bottom in zip(frames.items(), [0.473, 0.135]):
        name, gauge = SITES[site]
        y = bottom + 0.225
        ax = axes(fig, [0.093, bottom, 0.625, 0.224])
        ax.set_title(
            f"{name}   ·   USGS {gauge}",
            loc="left",
            fontsize=11.5,
            weight="bold",
            pad=9,
            color=INK,
        )
        if storm:
            f = data.loc[(data.index >= EVENT[0]) & (data.index < EVENT[1])]
            ax.set_xlim(*EVENT)
            ax.set_ylim(0, 165)
            ax.set_yticks([0, 40, 80, 120, 160])
            ax.set_xticks(pd.date_range(*EVENT, freq="D", inclusive="left"))
            ax.xaxis.set_major_formatter(dates.DateFormatter("%b %d"))
        else:
            f = data
            ax.set_xlim(START, END)
            ax.set_yscale("log")
            ax.set_ylim(0.003, 225)
            ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
            ax.minorticks_off()
            ax.set_xticks(pd.date_range(START, END, freq="MS", inclusive="left"))
            ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
            ax.axvspan(*EVENT, color="#E5ECEF", zorder=0)
        for key in ("regional", "observed", "selected"):
            color, style, _ = LINE[key]
            width = (
                (1.5 if storm else 0.85)
                if key == "regional"
                else (2.1 if storm else 1.15)
            )
            ax.plot(f.index, f[key], color=color, ls=style, lw=width)
            if storm and key != "regional":
                t = f[key].idxmax()
                ax.scatter(
                    t,
                    f.at[t, key],
                    s=59,
                    color=color,
                    edgecolors="white",
                    linewidth=1.15,
                    zorder=4,
                )
                ax.annotate(
                    f"{f.at[t, key]:.1f}",
                    (t, f.at[t, key]),
                    xytext=(18, 0) if key == "observed" else (13, -21),
                    textcoords="offset points",
                    ha="left",
                    weight="bold",
                    size=10,
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=.14",
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.9,
                    },
                )
        fig.add_artist(plt.Line2D([0.746, 0.746], [bottom, y], lw=0.8, color=RULE))
        x = 0.767
        if storm:
            p = peaks.loc[(gauge, "selected")]
            main = f"{abs(p.lag_hours):.0f} hours " + (
                "early" if p.lag_hours < 0 else "late"
            )
            metrics = [
                ("USGS peak", p.observed_utc.strftime("%b %d, %H:%M")),
                ("Model peak", p.modeled_utc.strftime("%b %d, %H:%M")),
                ("Peak error", f"{p.peak_bias_pct:+.0f}%"),
            ]
        else:
            s = summary.loc[(gauge, "test", "selected")]
            main = f"{s.modeled_million_m3 / s.observed_million_m3:.0%} of USGS volume"
            metrics = [
                ("Hourly NSE", f"{s.nse:.3f}"),
                ("Correlation", f"{s.correlation:.3f}"),
                ("Paired hours", f"{s.hours:,.0f}"),
            ]
        fig.text(x, y - 0.037, main, color=FIT, size=13, weight="bold")
        for j, (label, value) in enumerate(metrics):
            fig.text(x, y - 0.097 - j * 0.049, label, color=MUTED, size=9.7)
            fig.text(
                0.945,
                y - 0.097 - j * 0.049,
                value,
                color=INK,
                size=9.7,
                ha="right",
                weight="bold",
            )


def overview(frames, summary, peaks):
    fig = page(
        1,
        "Held-out hydrographs",
        "Fine-tuning leaves too little water in the river",
        "October 2023 through May 2024   ·   Each score uses only hours with a USGS observation at that gauge.",
    )
    traces(fig, frames, summary, peaks, False)
    footer(
        fig,
        "The shaded interval marks February 3–7. Breaks in the USGS line indicate missing data. Both simulations cover all 5,856 hours.",
    )
    return fig


def flood(frames, summary, peaks):
    fig = page(
        2,
        "February flood",
        "The model peaks early at half the observed flow",
        "February 3–7, 2024   ·   Both gauges have all 120 hourly readings. Dots mark the observed and fine-tuned peaks.",
    )
    traces(fig, frames, summary, peaks, True)
    footer(
        fig,
        "Excluding these five days, hourly NSE falls to "
        + " upstream and ".join(
            f"{summary.loc[(g, 'outside_feb_3_7', 'selected'), 'nse']:.3f}"
            for _, g in SITES.values()
        )
        + " downstream. Each score uses the remaining hours’ mean.",
    )
    return fig


def duration(frames, months):
    fig = page(
        3,
        "Flow duration and volume",
        "The model misses sustained flow through spring",
        "The left panels rank valid hours from highest to lowest flow. The right panels sum water volume on those same hours.",
    )
    legend(fig)
    for (site, f), bottom in zip(frames.items(), [0.48, 0.145]):
        name, gauge = SITES[site]
        a = axes(fig, [0.092, bottom, 0.334, 0.215])
        b = axes(fig, [0.56, bottom, 0.38, 0.215])
        a.set_title(
            f"{name}   ·   Flow duration",
            loc="left",
            color=INK,
            size=11.5,
            weight="bold",
            pad=9,
        )
        b.set_title(
            f"{name}   ·   Monthly volume",
            loc="left",
            color=INK,
            size=11.5,
            weight="bold",
            pad=9,
        )
        valid = f.dropna(subset=["observed"])
        exceed = 100 * np.arange(1, len(valid) + 1) / (len(valid) + 1)
        for key, (c, style, _) in LINE.items():
            a.plot(exceed, np.sort(valid[key])[::-1], color=c, lw=1.85, ls=style)
        a.set_yscale("log")
        a.set_ylim(0.003, 225)
        a.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        a.minorticks_off()
        a.set_ylabel("Flow (m³/s)", color=MUTED)
        a.set_xlim(0, 100)
        a.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        a.axvline(50, ls=":", lw=1, color=MUTED, zorder=0)
        for key in ("observed", "selected"):
            med = valid[key].median()
            a.scatter(50, med, s=27, color=LINE[key][0], zorder=5)
            a.annotate(
                f"{med:.2f}",
                (50, med),
                xytext=(5, 4 if key == "observed" else -14),
                textcoords="offset points",
                color=LINE[key][0],
                size=9.5,
                weight="bold",
            )
        x = months.loc[months.gauge == gauge]
        ids = np.arange(len(x))
        for offset, key, c in [(-0.19, "observed", OBS), (0.19, "selected", FIT)]:
            b.bar(ids + offset, x[key + "_million_m3"], width=0.35, color=c)
        b.set_ylim(0, 45)
        b.set_yticks([0, 10, 20, 30, 40])
        b.set_xticks(ids, pd.to_datetime(x.month).dt.strftime("%b"))
        b.set_ylabel("Million m³", color=MUTED)
    a.set_xlabel("Share of hours at or above each flow", labelpad=6, color=MUTED)
    b.set_xlabel("October 2023 through May 2024", labelpad=6, color=MUTED)
    footer(
        fig,
        "Dots show median flows in m³/s. Monthly volumes exclude hours missing USGS observations. The regional model appears only on the left.",
    )
    return fig


def spatial(root, divides, local, summary):
    import geopandas as gpd
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap

    file = root / "inputs/carmel.gpkg"
    polygons = (
        gpd.read_file(file, layer="divides")
        .to_crs(32610)
        .set_index("divide_id", verify_integrity=True)
    )
    if set(polygons.index) != set(divides.index):
        raise ValueError("The mapped catchments differ from the modeled catchments")
    polygons = polygons.join(divides)
    reaches = gpd.read_file(file, layer="flowpaths").to_crs(32610)
    river = reaches[
        reaches.mainstem == reaches.loc[reaches.id == "wb-3326500", "mainstem"].item()
    ]
    nodes = (
        gpd.read_file(file, layer="nexus")
        .to_crs(32610)
        .drop_duplicates("id")
        .set_index("id")
    )
    fig = page(
        4,
        "Catchment runoff",
        "The LSTM generates too little runoff before routing",
        "Accumulated depth in the 75 contributing catchments   ·   October 2023 through May 2024   ·   Area-weighted averages below each title",
    )
    rain = [500, 900, 1300, 1700, 2100, 2500, 2900]
    runoff = [0, 5, 20, 50, 100, 250, 500, 1000, 1500]
    blues = ["#ecf1fa", "#cbcde8", "#aaa5d6", "#8176b2", "#5a4795", "#382369"]
    greens = [
        "#fff1c9",
        "#f9cd8c",
        "#e8ab67",
        "#c1c59b",
        "#84b5a6",
        "#469692",
        "#157079",
        "#074459",
    ]
    xmin, ymin, xmax, ymax = polygons.total_bounds
    for i, (key, title) in enumerate(
        [
            ("precipitation_mm", "AORC precipitation"),
            ("regional_mm", "Regional runoff"),
            ("local_runoff_mm", "Fine-tuned runoff"),
        ]
    ):
        x = 0.053 + 0.304 * i
        ax = fig.add_axes([x, 0.323, 0.286, 0.415])
        values = polygons[key]
        levels, palette = (rain, blues) if i == 0 else (runoff, greens)
        if values.min() < levels[0] or values.max() > levels[-1]:
            raise ValueError("Carmel map scale does not cover the new data")
        cmap = ListedColormap(palette)
        norm = BoundaryNorm(levels, cmap.N)
        fig.text(
            x + 0.143, 0.746, title, ha="center", color=INK, weight="bold", size=12
        )
        mean = np.average(values, weights=polygons.area_km2)
        fig.text(
            x + 0.143,
            0.703,
            f"{mean:,.0f} mm",
            ha="center",
            color=OBS,
            weight="bold",
            size=14,
        )
        polygons.plot(
            column=key, ax=ax, cmap=cmap, norm=norm, linewidth=0.45, edgecolor="white"
        )
        river.plot(ax=ax, color="white", linewidth=2.2)
        river.plot(ax=ax, color=INK, linewidth=0.92)
        for n, location in enumerate(["nex-3326496", "nex-3326501"], start=1):
            point = nodes.loc[location].geometry
            ax.text(
                point.x,
                point.y,
                str(n),
                size=8,
                weight="bold",
                ha="center",
                va="center",
                color="white",
                bbox={
                    "boxstyle": "circle,pad=.34",
                    "fc": INK,
                    "ec": "white",
                    "lw": 0.8,
                },
            )
        if i == 0:
            ax.plot(
                [xmin + 1600, xmin + 11600],
                [ymin + 1350] * 2,
                color=INK,
                lw=1.7,
                solid_capstyle="butt",
            )
            ax.text(xmin + 6600, ymin + 2250, "10 km", ha="center", size=9, color=INK)
        ax.set_xlim(xmin - 1600, xmax + 800)
        ax.set_ylim(ymin - 1000, ymax + 4800)
        ax.set_axis_off()
        if i < 2:
            cax = fig.add_axes([x + 0.016, 0.292, 0.252 if i == 0 else 0.556, 0.018])
            cb = fig.colorbar(
                ScalarMappable(norm, cmap),
                ticks=levels,
                cax=cax,
                orientation="horizontal",
            )
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, pad=5, labelsize=8.8, colors=MUTED)
            cb.set_label(
                (
                    "Precipitation (mm)"
                    if i == 0
                    else "Local runoff before routing (mm)   ·   Same scale for both models"
                ),
                size=9.5,
                labelpad=6,
                color=MUTED,
            )
    upstream = local.loc[("11143200", "selected")]
    fig.text(
        0.056,
        0.147,
        f"Above Robles Del Rio, the LSTM generated {upstream.generated_million_m3:.2f} million m³. The router delivered {upstream.routed_million_m3:.2f} million m³.",
        size=12.5,
        weight="bold",
        color=INK,
    )
    paired = summary.loc[("11143200", "test", "selected")]
    fig.text(
        0.056,
        0.102,
        f"USGS recorded {paired.observed_million_m3:.2f} million m³ upstream in {paired.hours:,.0f} measured hours alone. Both modeled totals include all 5,856 hours.",
        size=10.5,
        color=MUTED,
    )
    footer(
        fig,
        "Modeled locations on the Carmel River     1   Robles Del Rio      2   Near Carmel                    NextGen hydrofabric v2.2   ·   UTM zone 10N",
    )
    return fig


def scorecard(summary):
    """First page of the PDF, with comparable estimates on identical observations."""
    fig = page(
        0,
        "Model evaluation",
        "The model tracks storms but misses most of the water",
        "Held-out hours   ·   October 1, 2023 through May 31, 2024 UTC   ·   75 catchments   ·   Two nested USGS gauges",
    )
    fig.text(
        0.056,
        0.752,
        "Fine-tuning cut errors relative to the regional LSTM. The monthly baseline still had lower mean absolute error at both gauges.",
        size=10.8,
        color=INK,
    )
    fig.text(
        0.056,
        0.717,
        "The next priority is to sustain runoff between storms. The model missed about 90% of observed volume from March to May.",
        size=10.8,
        color=INK,
    )
    cols = [0.367, 0.513, 0.66, 0.798, 0.935]
    fig.text(0.062, 0.652, "Model", weight="bold", color=MUTED, size=10.5)
    for x, head in zip(
        cols, ["NSE", "NSE excl. flood", "RMSE (m³/s)", "MAE (m³/s)", "Volume bias"]
    ):
        fig.text(x, 0.652, head, ha="right", weight="bold", color=MUTED, size=10.5)
    for top, (name, gauge) in zip([0.594, 0.374], SITES.values()):
        n = summary.loc[(gauge, "test", "selected"), "hours"]
        fig.add_artist(
            plt.Line2D([0.056, 0.945], [top + 0.038] * 2, lw=0.9, color=RULE)
        )
        fig.text(
            0.062,
            top,
            f"{name}   ·   {n:,} paired hours",
            size=11,
            color=OBS,
            weight="bold",
        )
        for i, (model, label) in enumerate(
            [
                ("regional", "Regional LSTM"),
                ("monthly", "Monthly baseline"),
                ("selected", "Fine-tuned LSTM"),
            ]
        ):
            s = summary.loc[(gauge, "test", model)]
            rest = summary.loc[(gauge, "outside_feb_3_7", model), "nse"]
            row = [
                f"{s.nse:.3f}",
                f"{rest:.3f}",
                f"{s.rmse_m3s:.2f}",
                f"{s.mae_m3s:.2f}",
                f"{s.bias_pct:+.1f}%",
            ]
            style = {
                "size": 10.6,
                "weight": "bold" if i == 2 else "normal",
                "color": FIT if i == 2 else INK,
            }
            y = top - 0.046 * (i + 1)
            fig.text(0.062, y, label, **style)
            for x, value in zip(cols, row):
                fig.text(x, y, value.replace("-", "−"), ha="right", **style)
    fig.add_artist(plt.Line2D([0.056, 0.945], [0.205, 0.205], lw=0.9, color=RULE))
    fig.text(
        0.056,
        0.164,
        "The monthly baseline uses each gauge’s mean for that calendar month during October 2018–September 2022.",
        color=MUTED,
        size=10.3,
    )
    fig.text(
        0.056,
        0.124,
        "The sensitivity check removes February 3–7 after identifying the largest flood. It recomputes NSE on the remaining hours.",
        color=MUTED,
        size=10.3,
    )
    footer(
        fig,
        "NSE above zero beats the period mean on squared error. RMSE is root mean square error. MAE is mean absolute error.",
    )
    return fig


def main():
    from matplotlib.backends.backend_pdf import PdfPages

    project = Path(__file__).resolve().parents[1]
    root = project / "runs/carmel"
    out = project / "development_logs_and_review/verification/carmel"
    out.mkdir(exist_ok=True)
    frames = read_cases(root)
    summary, peaks, months = diagnostics(frames)
    verify_scores(root, summary)
    local, divides = local_totals(root, frames)
    sensitivity(frames).to_csv(
        out / "sensitivity.csv", index=False, float_format="%.9g"
    )
    for name, table in [
        ("scores", summary),
        ("peaks", peaks),
        ("monthly", months),
        ("runoff", local),
    ]:
        table.to_csv(out / f"{name}.csv", index=name != "monthly", float_format="%.9g")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.labelsize": 10,
            "axes.unicode_minus": True,
        }
    )
    with PdfPages(
        out / "carmel-quality.pdf",
        metadata={"Title": "Carmel River | Distributed LSTM evaluation"},
    ) as pdf:
        cover = scorecard(summary)
        pdf.savefig(cover)
        plt.close(cover)
        plots = [
            ("01-hydrographs", overview(frames, summary, peaks)),
            ("02-february-flood", flood(frames, summary, peaks)),
            ("03-flow-duration", duration(frames, months)),
            ("04-runoff-maps", spatial(DATA, divides, local, summary)),
        ]
        for name, fig in plots:
            pdf.savefig(fig)
            fig.savefig(out / f"{name}.png", dpi=210)
            plt.close(fig)
    print(out / "carmel-quality.pdf")


if __name__ == "__main__":
    main()
