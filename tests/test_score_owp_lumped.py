"""Spatial isolation and one-shot scoring of the OWP snow control."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_owp_lumped

    return score_owp_lumped


def test_selection_requires_complete_validation_on_fitting_basins(scorer, tmp_path):
    train = ["00000001", "00000002", "00000003"]
    frame = pd.DataFrame({"basin": train, "status": "ok", "target": scorer.TARGET})
    for epoch in range(1, 30):
        # Epochs 3 and 8 tie on median NSE despite a much lower mean than epoch 1.
        frame["nse"] = [-30, 0.8, 0.9] if epoch in (3, 8) else [0.1, 0.2, 0.3]
        frame.to_csv(tmp_path / f"validation_epoch{epoch:03d}.csv", index=False)
    with pytest.raises(FileNotFoundError):
        scorer.select_epoch(tmp_path, train)
    last = tmp_path / "validation_epoch030.csv"
    frame.to_csv(last, index=False)
    assert scorer.select_epoch(tmp_path, train)[0] == 3
    frame.loc[0, "basin"] = "00000004"
    frame.to_csv(last, index=False)
    with pytest.raises(ValueError, match="validation scores"):
        scorer.select_epoch(tmp_path, train)


def test_metrics_mask_missing_observations_and_keep_signed_predictions(scorer):
    part = pd.DataFrame({"observed": [1.0, np.nan, 3.0], "predicted": [1, 99, 2]})
    result = scorer.metrics(part)
    assert result["valid"] == 2
    assert result["nse"] == 0.5 and result["volume_bias_pct"] == -25
    assert result["passed"]
    part["predicted"] = [-1, 99, 2]
    assert scorer.metrics(part)["volume_bias_pct"] == -75
    part["observed"] = 0
    assert scorer.metrics(part)["status"] == "zero observed volume"
    assert not scorer.metrics(part)["passed"]


def test_frozen_replay_scores_both_periods_once(scorer, tmp_path, monkeypatch, data):
    # Use a short synthetic replay to check publication and period slicing.
    train = [f"{n:08d}" for n in range(1, 50)]
    test = [f"{n:08d}" for n in range(50, 77)]
    fit, held = tmp_path / "fit.txt", tmp_path / "test.txt"
    cfg = data(
        hourly=True,
        epochs=30,
        train_basin_file=fit,
        validation_basin_file=fit,
        test_basin_file=held,
    )
    fit.write_text("\n".join(train))
    held.write_text("\n".join(train[:1] + test[1:]))
    cfg.dump(tmp_path / "config.yml")
    with pytest.raises(ValueError, match="disjoint"):
        scorer.score(tmp_path)
    held.write_text("\n".join(test))
    clock = pd.date_range("2001-01-03 02:00", periods=22, freq="h")
    monkeypatch.setattr(scorer, "START", clock[0])
    monkeypatch.setattr(scorer, "WY2013", clock[12])
    monkeypatch.setattr(scorer, "STOP", pd.Timestamp("2001-01-04"))
    monkeypatch.setattr(scorer, "select_epoch", lambda *_: (1, [0.8] * 30))
    path = tmp_path / "model_epoch001.pt"
    torch.save(scorer.NgenLSTM.from_config(cfg).state_dict(), path)
    state = {
        "epoch": 1,
        "train_basins": train,
        "weight_sha256": scorer._weight_digest(path),
    }
    torch.save(state, path.with_suffix(".state.pt"))
    monkeypatch.setattr(scorer, "HourlyCamelsDataset", lambda *a, **kw: kw["period"])
    calls = []

    def replay(model, dataset, device):
        calls.append(dataset)
        observed = np.tile(np.arange(22), len(test))
        return None, pd.DataFrame(
            {
                "date": np.tile(clock, len(test)),
                "basin": np.repeat(test, len(clock)),
                "target": scorer.TARGET,
                "observed": observed,
                "predicted": np.where(observed < 12, -1, observed),
                "predicted_cfs": 9999,
            }
        )

    monkeypatch.setattr(scorer, "evaluate", replay)
    scorer.score(tmp_path)
    with pytest.raises(FileExistsError):
        scorer.score(tmp_path)
    assert calls == ["test"]
    output = tmp_path / "holdout"
    summary = pd.read_csv(output / "summary.csv", index_col="period")
    assert summary.at["WY2013", "passed"] == 27
    assert summary.at["full", "passed"] == 0
    assert len(pd.read_csv(output / "metrics.csv")) == 54
    pred = pd.read_csv(output / "predictions.csv")
    assert "predicted_cfs" not in pred and pred.predicted.min() == -1
    assert json.loads((output / "selection.json").read_text())["epoch"] == 1
