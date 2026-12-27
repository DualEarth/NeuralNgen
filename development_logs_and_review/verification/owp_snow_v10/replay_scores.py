"""Summarize the recorded regional run. Only saved scores and series are read."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "runs/owp_snow_distributed_v10"
HOLDOUT = RUN / "holdout"


def response(frame):
    """Decompose NSE and check the effect of a constant time offset."""
    y, q = frame.observed_m3s.to_numpy(), frame.predicted_m3s.to_numpy()
    valid = np.isfinite(y)
    obs, sim = y[valid], q[valid]
    r = np.corrcoef(obs, sim)[0, 1]
    ratio = sim.std() / obs.std()
    shift = (sim.mean() - obs.mean()) / obs.std()
    nse = 1 - np.square(sim - obs).mean() / obs.var()
    np.testing.assert_allclose(nse, r**2 - (ratio - r) ** 2 - shift**2)

    # The interior hours keep identical observations for every candidate.
    # Only a diagnostic ceiling. No change to the stored predictions.
    i = np.flatnonzero(valid[24:-24]) + 24
    lags = np.arange(-24, 25)
    correlations = np.array([np.corrcoef(y[i], q[i + lag])[0, 1] for lag in lags])
    scores = correlations**2
    return {
        "hours": len(obs),
        "nse": nse,
        "bias_pct": 100 * (sim.sum() / obs.sum() - 1),
        "correlation": r,
        "sd_ratio": ratio,
        "affine_ceiling": r**2,
        "mean_corrected_ceiling": nse + shift**2,
        "interior_hours": len(i),
        "interior_affine_ceiling": scores[24],
        "interior_time_and_affine_ceiling": scores.max(),
        "lag_h": lags[correlations.argmax()],
        "lag_h_abs": lags[scores.argmax()],
    }


def main():
    meta = json.loads((RUN / "study.json").read_text())
    ids = {
        b["gauges"][0]["location_id"]: b["camels_hourly"]["gauge_id"]
        for b in meta["basins"]
    }
    history = pd.read_csv(RUN / "history.csv")
    best = json.loads((HOLDOUT / "provenance.json").read_text())["best"]
    assert best == json.loads((RUN / "best.json").read_text())
    assert history.loc[history.validation_loss.idxmin(), "epoch"] == best["epoch"]
    val = pd.read_csv(RUN / "validation_history.csv")
    val["usgs_id"] = val.location_id.map(ids)
    assert val.usgs_id.nunique() == 41 and not val.usgs_id.isna().any()
    val["passed"] = (val.nse >= 0.5) & (val.volume_bias_pct.abs() <= 25)
    np.testing.assert_allclose(
        val.groupby("pass_count").normalized_mse.mean(), history.validation_loss
    )
    paired = val.pivot(
        index="usgs_id",
        columns="pass_count",
        values=["nse", "volume_bias_pct", "normalized_mse"],
    )
    paired.columns = [f"{k}_{p}" for k, p in paired.columns]
    paired["loss_change"] = paired.normalized_mse_162 - paired.normalized_mse_72
    paired["nse_change"] = paired.nse_162 - paired.nse_72
    paired.to_csv(HERE / "validation.csv", float_format="%.10g")

    predictions = pd.read_csv(
        RUN / f"epoch-{best['epoch']:03d}/validation_predictions.csv",
        parse_dates=["time"],
    )
    replay = []
    for location, group in predictions.groupby("location_id"):
        assert pd.DatetimeIndex(group.time).equals(
            pd.date_range("2011-10-01", periods=8784, freq="h")
        )
        result = response(group)
        np.testing.assert_allclose(result["nse"], paired.at[ids[location], "nse_72"])
        replay.append({"usgs_id": ids[location], **result})
    temporal = pd.DataFrame(replay)
    temporal.to_csv(HERE / "source_validation.csv", index=False, float_format="%.10g")
    scores = pd.read_csv(HOLDOUT / "metrics.csv", dtype={"usgs_id": str})
    checks = []
    for row in scores.loc[scores.period == "test"].itertuples():
        frame = pd.read_csv(HOLDOUT / f"{row.usgs_id}.csv", parse_dates=["time"])
        test = frame.loc[frame.phase == "test"]
        assert pd.DatetimeIndex(test.time).equals(
            pd.date_range("2012-10-01", periods=8760, freq="h")
        )
        data = response(test)
        np.testing.assert_allclose(
            [data["hours"], data["nse"], data["bias_pct"]],
            [row.valid, row.nse, row.volume_bias_pct],
        )
        checks.append({"usgs_id": row.usgs_id, **data})
    test = pd.DataFrame(checks)
    assert len(test) == 26 and test.hours.sum() == 211277
    test.to_csv(HERE / "test.csv", float_format="%.10g", index=False)
    for label, rows in (("validation", temporal), ("test", test)):
        print(
            label,
            len(rows),
            "later",
            (rows.lag_h > 0).sum(),
            "median lag",
            rows.lag_h.median(),
            "boundary",
            (rows.lag_h.abs() == 24).sum(),
        )
    print(test.median(numeric_only=True))
    print((test.filter(like="ceiling") < 0.5).sum())
    print("Validation NSE improved", (paired.nse_change > 0).sum())
    print("Validation loss improved", (paired.loss_change < 0).sum())


if __name__ == "__main__":
    main()
