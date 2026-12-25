"""Compare two fixed scratch runs on paired USGS hours. Run from the project root."""

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/carmel_arroyo_seco"
SINGLE = ROOT / "runs/carmel/scratch"
OUTPUT = ROOT / "development_logs_and_review/verification/carmel_arroyo_seco"
CLOCK = pd.date_range("2023-10-01", "2024-06-01", inclusive="left", freq="h")
SITES = {
    "nex-3326496": ("carmel", "Robles Del Rio", "11143200"),
    "wb-3326500": ("carmel", "Near Carmel", "11143250"),
    "nex-3333054": ("arroyo_seco", "Arroyo Seco near Pasadena", "11098000"),
}


def paired(site, basin, gauge):
    """Require the original observations and their gaps in both replays."""
    source = Path("/data/ngen") / basin
    meta = json.loads((source / "observations.json").read_text())
    if meta["gauges"][gauge]["location_id"] != site:
        raise ValueError(f"Unexpected USGS location for {site}")
    obs = pd.read_csv(source / "observations.csv")
    obs["time"] = pd.to_datetime(obs.time, utc=True).dt.tz_localize(None)
    obs = obs[obs.location_id == site].set_index("time").discharge_m3s
    frame = pd.DataFrame({"USGS": obs.loc[CLOCK]})
    paths = {
        "Joint": RUN / f"test-{basin}",
        "Carmel only": SINGLE / "test-selected"
        if basin == "carmel"
        else RUN / f"test-{basin}-carmel-only",
    }
    scores = []
    for name, path in paths.items():
        data = pd.read_csv(path / "predictions.csv", parse_dates=["time"])
        data = data[data.location_id == site].set_index("time")
        if not CLOCK.equals(data.index) or not np.isfinite(data.predicted_m3s).all():
            raise ValueError(f"Missing or misaligned predictions for {site} in {path}")
        np.testing.assert_allclose(
            data.observed_m3s, frame.USGS, equal_nan=True, atol=1e-12, rtol=1e-12
        )
        frame[name] = data.predicted_m3s
        good = frame.USGS.notna()
        y, p = frame.loc[good, ["USGS", name]].to_numpy().T
        mse = np.mean((p - y) ** 2)
        row = {
            "station": gauge,
            "location_id": site,
            "model": name,
            "valid": len(y),
            "nse": 1 - mse / y.var(),
            "rmse_m3s": np.sqrt(mse),
            "volume_bias_pct": 100 * (p.sum() / y.sum() - 1),
            "observed_mean_m3s": y.mean(),
            "predicted_mean_m3s": p.mean(),
            "observed_peak_m3s": y.max(),
            "predicted_peak_m3s": p.max(),
        }
        saved = pd.read_csv(path / "metrics.csv").set_index("location_id").loc[site]
        for field in ["valid", "nse", "rmse_m3s", "volume_bias_pct"]:
            np.testing.assert_allclose(row[field], saved[field], rtol=1e-9, atol=1e-10)
        scores.append(row)
    return frame, scores


def main():
    best = json.loads((RUN / "best.json").read_text())
    scores = []
    navy, blue, amber, gray = "#162e45", "#006f85", "#c1581a", "#6b7886"
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 8.2))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.81, bottom=0.125, hspace=0.58)
    fig.text(
        0.085,
        0.938,
        "Two rivers, one shared LSTM",
        fontsize=22,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.085,
        0.895,
        f"Hourly discharge   /   October 2023 – May 2024   /   Joint model, epoch {best['epoch']}",
        color=gray,
        fontsize=11,
    )
    for ax, (site, (basin, label, gauge)) in zip(axes, SITES.items()):
        frame, rows = paired(site, basin, gauge)
        scores.extend(rows)
        ax.plot(frame.index, frame.USGS, color=navy, lw=1.1, label="USGS")
        ax.plot(
            frame.index,
            frame["Carmel only"],
            color=amber,
            lw=1.2,
            ls="--",
            label="Carmel only",
        )
        ax.plot(frame.index, frame.Joint, color=blue, lw=1.35, label="Joint")
        ax.set_title(
            f"{label}  ·  {gauge}",
            loc="left",
            fontsize=12,
            color=navy,
            weight="bold",
            pad=10,
        )
        ax.set_title(
            f"NSE     Joint {rows[0]['nse']:.3f}     Carmel only {rows[1]['nse']:.3f}",
            loc="right",
            color=gray,
            fontsize=10,
            pad=10,
        )
        ax.set_ylabel("m³/s", color=navy, fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=gray)
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#e1e7ec", lw=0.7)
        ax.set_xlim(CLOCK[0], CLOCK[-1])
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].legend(
        loc="lower right", bbox_to_anchor=(1, 1.40), frameon=False, ncol=3, fontsize=10
    )
    fig.text(
        0.085,
        0.05,
        "Gaps mark missing USGS data. Scores use the same observed hours for both models. Only the joint fit trained on Pasadena.",
        fontsize=9.5,
        color=gray,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "test-hydrographs.png", dpi=190)
    plt.close(fig)
    pd.DataFrame(scores).to_csv(
        OUTPUT / "paired_scores.csv", index=False, float_format="%.10g"
    )
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    main()
