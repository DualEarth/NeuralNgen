"""Compare training and validation support at the 13 fitted regional gauges."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neuralngen.distributed.data import load_study

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
DATA = Path("/data/ngen")


def summarize(study, gauge, observed):
    net = study.domain.network
    # Collect every divide whose downstream path reaches a measured face.
    upstream = np.isin(np.arange(len(net)), gauge.faces)
    for i in reversed(range(len(net))):
        j = net.downstream[i]
        if j >= 0 and upstream[j]:
            upstream[i] = True
    area = np.asarray(net.area_km2)[upstream]
    np.testing.assert_allclose(area.sum(), gauge.area_km2, rtol=1e-12)
    row = {"location_id": gauge.location_id, "area_km2": gauge.area_km2}
    for phase in ("train", "validation"):
        period = getattr(study, phase)
        rain = study.domain.forcing[:, period, 0].numpy()[upstream]
        series = observed[period]
        row[phase + "_valid"] = np.isfinite(series).sum()
        row[phase + "_rain_mm_h"] = np.average(rain.mean(axis=1), weights=area)
        row[phase + "_flow_mm_h"] = np.nanmean(series)
    for field in ("rain", "flow"):
        row[field + "_ratio"] = (
            row[f"validation_{field}_mm_h"] / row[f"train_{field}_mm_h"]
        )
    return row


def verify_scales(frame):
    """Use the same 13 validation denominators for both updates of each branch."""
    base = pd.read_csv(RUNS / "coast_30_round_02/validation_history.csv")
    trial = HERE.parent / "development_logs_and_review/verification/coastal/scales"
    sites = frame.set_index("location_id", verify_integrity=True)
    rows = []
    for epoch in (23, 24):
        for arm, values in (
            ("gauge", base[base.epoch == epoch]),
            ("pooled_depth", pd.read_csv(trial / f"pooled-{epoch}.csv")),
        ):
            indexed = values.set_index("location_id", verify_integrity=True).reindex(
                sites.index
            )
            if not (
                indexed.epoch.eq(epoch) & indexed.valid.eq(sites.validation_valid)
            ).all():
                raise ValueError(
                    f"{arm} validation mask counts differ in epoch {epoch}"
                )
            loss = (indexed.rmse_m3s / sites.scale_m3s) ** 2
            np.testing.assert_allclose(loss, indexed.normalized_mse, rtol=1e-12)
            rows.extend(
                {
                    "epoch": epoch,
                    "training_scale": arm,
                    "location_id": key,
                    "normalized_mse": value,
                }
                for key, value in loss.items()
            )
    diagnostic = pd.DataFrame(rows)
    print(diagnostic.groupby(["epoch", "training_scale"]).normalized_mse.mean())
    diagnostic.to_csv(HERE / "data/scale_validation.csv", index=False)


def main():
    first = json.loads((RUNS / "coast_30_pair/decision.json").read_text())
    cases = first["training"] + [first["gauge"]] + first["rule"]["additional"]
    regional = json.loads((RUNS / "coast_30_round_02/study.json").read_text())
    rows = []
    hourly = np.zeros(35064)
    for key, record in zip(cases, regional["basins"], strict=True):
        base = DATA / "coastal" if key.isdecimal() else DATA
        study = load_study(base / key / "inputs/case.json")
        if list(study.domain.network.divide_ids) != record["network"]["divide_ids"]:
            raise ValueError(f"{key} differs from the fitted inventory")
        y = study.observed[:, study.train].numpy()
        scales = np.asarray(record["gauge_scales_m3s"])
        np.testing.assert_array_equal(
            np.isfinite(y).sum(axis=1), record["training_observations"]
        )
        error = (y / scales[:, None]) ** 2 / np.asarray(
            record["training_observations"]
        )[:, None]
        hourly += np.nansum(error, axis=0)
        for gauge, depth, scale in zip(
            study.gauges, study.observed_depth().numpy(), scales, strict=True
        ):
            rows.append(
                {"basin": key, "scale_m3s": scale, **summarize(study, gauge, depth)}
            )
    frame = pd.DataFrame(rows)
    coefficients = (frame.area_km2 / (3.6 * frame.scale_m3s)) ** 2
    frame["depth_error_share"] = coefficients / coefficients.sum()
    print("Two largest equal-depth shares", frame.depth_error_share.nlargest(2).sum())
    # Set every modeled discharge to zero and apply the production window boundaries.
    stops = np.arange(210) * len(hourly) // 209
    losses = np.add.reduceat(hourly, stops[:-1]) / len(frame)
    windows = pd.DataFrame(
        {
            "window": np.arange(1, 210),
            "start_hour": stops[:-1],
            "hours": np.diff(stops),
            "zero_flow_loss_contribution": losses,
            "fraction": losses / losses.sum(),
        }
    )
    windows.to_csv(HERE / "data/windows.csv", index=False)
    print("Largest ten windows", windows.fraction.nlargest(10).sum())
    print("First year", hourly[:8760].sum() / hourly.sum())
    print("Final 13 windows", windows.fraction.tail(13).sum())
    frame.to_csv(HERE / "data/periods.csv", index=False)
    verify_scales(frame)
    print(frame[["rain_ratio", "flow_ratio"]].agg(["min", "median", "max"]))


if __name__ == "__main__":
    main()
