"""Audit completed coastal fits using the hourly records and saved decisions.

This check is independent of the training and evaluation code. It reads only
published transfers, including failed attempts. Streamflow scores remain in
the experiment record, separate from the paper's implementation diagnostics.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
TIMES = pd.date_range("2018-09-01", "2024-06-01", freq="h", inclusive="left", tz="UTC")
PHASES = np.repeat(["train", "validation", "test"], [35064, 8760, 5856])


def read(path):
    return json.loads(path.read_text())


def table(path):
    return pd.read_csv(path, float_precision="round_trip")


def check_fit(run, decision, study):
    history = table(run / "history.csv").set_index("epoch", verify_integrity=True)
    epochs = list(range(1, 31))
    if (
        history.index.tolist() != epochs
        or not history.updates.eq(209).all()
        or not history.routing_device.eq("cuda:0").all()
        or study["device"] != "cuda:0"
        or len(study["basins"]) != len(decision["training"])
    ):
        raise ValueError(f"{run} unexpected regional training inventory")
    switch = study.get("pooled_depth_after")
    if switch != decision.get("pooled_depth_after"):
        raise ValueError(f"{run} inconsistent training schedule")
    if switch is not None:
        expected = ["gauge" if i <= switch else "pooled_depth" for i in epochs]
        if history.training_scale.tolist() != expected:
            raise ValueError(f"{run} incorrect scale transition")
        depth = [
            3.6 * scale / gauge["area_km2"]
            for basin in study["basins"]
            for scale, gauge in zip(
                basin["pooled_scales_m3s"], basin["gauges"], strict=True
            )
        ]
        np.testing.assert_allclose(depth, depth[0], rtol=1e-12)
    gauges = {
        g["location_id"]: (scale, valid)
        for b in study["basins"]
        for g, scale, valid in zip(
            b["gauges"],
            b["gauge_scales_m3s"],
            b["validation_observations"],
            strict=True,
        )
    }
    validation = table(run / "validation_history.csv")
    if (
        sum(len(b["gauges"]) for b in study["basins"]) != len(gauges)
        or set(validation.location_id) != set(gauges)
        or not validation.status.eq("ok").all()
        or not validation.hours.eq(8760).all()
    ):
        raise ValueError(f"{run} incomplete validation record")
    # Reconstruct selection without using the logged epoch objective.
    index = pd.MultiIndex.from_product([epochs, list(gauges)])
    v = validation.set_index(["epoch", "location_id"], verify_integrity=True)
    if not v.index.sort_values().equals(index.sort_values()):
        raise ValueError(f"{run} missing or unexpected gauge epochs")
    counts = v.valid.unstack().reindex(columns=gauges)
    scales, valid = np.array(list(gauges.values())).T
    if not counts.eq(valid).all().all():
        raise ValueError(f"{run} validation support changed across epochs")
    errors = v.rmse_m3s.unstack().reindex(columns=gauges).to_numpy() / scales
    losses = np.mean(errors**2, axis=1)
    np.testing.assert_allclose(losses, history.validation_loss, rtol=1e-12)
    epoch = int(np.argmin(losses)) + 1
    if epoch != decision["epoch"] or epoch != read(run / "best.json")["epoch"]:
        raise ValueError(f"{run} selected weights disagree with validation errors")
    selected = (run / read(run / "best.json")["config"]).parent
    local = table(selected / "validation_divides.csv").set_index(
        "divide_id", verify_integrity=True
    )
    ids = [d for b in study["basins"] for d in b["network"]["divide_ids"]]
    dry = local.local_runoff_mm.eq(0).sum()
    if (
        len(local) != len(ids)
        or set(local.index) != set(ids)
        or not local.hours.eq(8760).all()
        or not local.local_runoff_mm.ge(0).all()
        or not np.isfinite(local.local_runoff_mm).all()
        or dry != history.loc[epoch, "zero_runoff_validation_divides"]
    ):
        raise ValueError(f"{run} inconsistent selected divide totals")
    return {
        "basins": len(study["basins"]),
        "gauges": len(gauges),
        "divides": sum(len(b["network"]["divide_ids"]) for b in study["basins"]),
        "cells": sum(b["channel_cells"] for b in study["basins"]),
        "epochs": len(history),
        "updates": history.updates.sum(),
        "clipped": history.clipped_updates.sum(),
        "zero_gradients": history.zero_gradient_updates.sum(),
        "max_train_balance_m3": history.max_abs_balance_m3.max(),
        "selected_epoch": epoch,
        "selected_dry_divides": dry,
        "max_selection_difference": abs(losses - history.validation_loss).max(),
    }


def check_transfer(run, decision, study):
    gauge = decision["gauge"]
    folder = run / f"transfer-{gauge}"
    record = read(folder / "provenance.json")
    if (
        record["fit_signature"] != study["fingerprint"]
        or record["best"] != read(run / "best.json")
        or gauge in decision["training"]
        or record["spinup_hours"] != 720
    ):
        raise ValueError(f"{run} unexpected source or target")
    case = Path(record["case"])
    reference = table(case.parent / read(case)["observations"])
    series = table(folder / "predictions.csv")
    for data, times in ((reference, TIMES), (series, TIMES[720:])):
        if not pd.DatetimeIndex(pd.to_datetime(data.time, utc=True)).equals(times):
            raise ValueError(f"{run} incomplete calendar")
    (location,) = reference.location_id.unique()
    if (
        not series.location_id.eq(location).all()
        or record["usgs_by_location"] != {location: gauge}
        or not np.array_equal(series.phase, PHASES)
        or not np.isfinite(series[["predicted_m3s", "balance_m3"]]).all().all()
    ):
        raise ValueError(f"{run} invalid transfer series")
    y = reference.discharge_m3s.to_numpy()[720:]
    q = series.predicted_m3s.to_numpy()
    np.testing.assert_allclose(y, series.observed_m3s, rtol=1e-12, atol=1e-14)
    metrics = table(folder / "metrics.csv").set_index("period", verify_integrity=True)
    errors = []
    if set(metrics.index) != {"full", "train", "validation", "test"}:
        raise ValueError(f"{run} missing calendar period")
    for name in ("full", "train", "validation", "test"):
        mask = np.isfinite(y)
        if name != "full":
            mask &= PHASES == name
        obs, sim = y[mask], q[mask]
        nse = 1 - np.mean((sim - obs) ** 2) / np.var(obs)
        bias = 100 * (sim.sum() / obs.sum() - 1)
        row = metrics.loc[name]
        if row.valid != len(obs):
            raise ValueError(f"{run} incorrect hourly mask for {name}")
        errors.extend([abs(nse - row.nse), abs(bias - row.volume_bias_pct)])
        if name == "full":
            errors.extend(
                [abs(nse - decision["nse"]), abs(bias - decision["volume_bias_pct"])]
            )
            rule = decision["rule"]
            passed = (
                nse >= rule["minimum_nse"]
                and abs(bias) <= rule["maximum_absolute_volume_bias_pct"]
            )
            if passed != decision["passed"] or len(obs) != decision["valid"]:
                raise ValueError(f"{run} stored decision disagrees with gauge archive")
            print(
                f"{gauge} paired volumes in million cubic metres, "
                f"observed {obs.sum() * 0.0036:.6f}, simulated {sim.sum() * 0.0036:.6f}"
            )
    if not np.isfinite(errors).all() or max(errors) > 1e-10:
        raise ValueError(f"{run} scores disagree with the hourly archive")
    return {
        "target": gauge,
        "hours": len(series),
        "valid": np.isfinite(y).sum(),
        "max_transfer_balance_m3": series.balance_m3.abs().max(),
        "max_score_difference": max(errors),
        "model_sha256": record["model_sha256"],
    }


def main():
    rows = []
    plan = read(HERE.parent / "configs/coastal/plan.json")
    expected = list(plan["initial"])
    for index, target in enumerate(plan["holdouts"], 1):
        name = "coast_30_pair" if index == 1 else f"coast_30_round_{index:02d}"
        run = RUNS / name
        if not (run / "decision.json").is_file():
            break
        decision = read(run / "decision.json")
        if decision["training"] != expected or decision["gauge"] != target:
            raise ValueError(f"{run} unexpected gauge assignment")
        expected.append(target)
        if index == 1:
            expected.extend(plan["additional"])
        study = read(run / "study.json")
        rows.append(
            {
                "round": index,
                **check_fit(run, decision, study),
                **check_transfer(run, decision, study),
            }
        )
    if not rows:
        raise FileNotFoundError("No completed regional runs")
    pd.DataFrame(rows).to_csv(HERE / "data/regional_checks.csv", index=False)


if __name__ == "__main__":
    main()
