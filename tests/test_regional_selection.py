"""Rank full frozen hydraulic evaluations and keep the historical rule intact."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed.diagnostics import (
    SKILL_SELECTION,
    validation_rank,
    validation_skill,
)


def test_joint_targets_and_ties():
    base = pd.DataFrame(
        {
            "status": ["ok", "ok", "ok", "constant", "missing"],
            "nse": [0.5, 0.49, 0.7, np.nan, np.nan],
            "volume_bias_pct": [-25, 0, 25.01, 12, np.nan],
        }
    )
    row = validation_skill(base)
    assert row["passed_gauges"] == 1
    assert row["median_abs_bias_pct"] == 18.5
    assert row["median_nse"] == 0.5
    # Same gauge needs to meet both criteria. Ties use continuous summaries.
    assert validation_rank(row) < validation_rank(
        dict(row, passed_gauges=0, median_nse=0.99)
    )
    assert validation_rank(row) < validation_rank(
        dict(row, median_nse=0.49, median_abs_bias_pct=0)
    )
    assert validation_rank(row) < validation_rank(dict(row, median_abs_bias_pct=20))
    unknown = validation_skill(base.assign(volume_bias_pct=np.nan))
    assert validation_rank(unknown) == (0, -0.5, np.inf)
    for key, v in (
        ("median_nse", np.nan),
        ("passed_gauges", -1),
        ("median_abs_bias_pct", None),
    ):
        with pytest.raises(ValueError):
            validation_rank({**row, key: v})


def test_validate_winner_against_every_gauge(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_coastal_holdout as checks

    model = torch.nn.Linear(2, 1)
    model.fit_signature = "study"
    history, metrics = [], []
    # First minimum loss is epoch 1. Equal skill at 2 and 3 selects epoch 2.
    for epoch, loss, score in [(1, 0.08, 0.49), (2, 0.12, 0.5), (3, 0.11, 0.5)]:
        panel = pd.DataFrame(
            {
                "location_id": ["x", "y", "z"],
                "status": ["ok"] * 3,
                "valid": [44, 33, 43],
                "epoch": epoch,
                "pass_count": 2 * epoch,
                "nse": [score, 0.88, -1.0],
                "volume_bias_pct": [25.0, -18.0, 30.0],
            }
        )
        metrics.extend(panel.to_dict("records"))
        history.append(
            dict(
                epoch=epoch,
                pass_count=2 * epoch,
                validation_loss=loss,
                routing_device="cpu",
                **validation_skill(panel),
            )
        )
    best = {**history[1], "selection": SKILL_SELECTION}
    devices = {"device": "cpu", "routing_device": "cpu"}
    settings = {**devices, "cudnn_rnn_precision": "ieee"}
    ck = {
        **settings,
        "epoch": 3,
        "passes": [{"pass_count": n} for n in range(1, 7)],
        "progress": {**devices, "pass": 6},
        "history": history,
        "selection": SKILL_SELECTION,
        "best_epoch": 2,
        "best_model": model.state_dict(),
        "fingerprint": "study",
        "validation_history": metrics,
        "best_loss": 0.12,
    }
    (tmp_path / "study.json").write_text(
        json.dumps(
            {
                **settings,
                "selection": SKILL_SELECTION,
                "fingerprint": "study",
                "response_fit": {"evaluation_passes": [2, 4, 6]},
                "gauges": [{"location_id": g} for g in ("x", "y", "z")],
                "validation_observations": [44, 33, 43],
            }
        )
    )
    original = deepcopy(ck)

    def verify():
        pd.DataFrame(ck["history"]).to_csv(tmp_path / "history.csv", index=False)
        torch.save(ck, tmp_path / "latest.pt")
        checks._check_fit(tmp_path, 3, model, best)

    verify()
    ck["progress"]["routing_device"] = "cuda:0"
    with pytest.raises(ValueError, match="optimizer device"):
        verify()
    ck = deepcopy(original)
    ck["history"][-1]["routing_device"] = "cuda:0"
    with pytest.raises(ValueError, match="Regional devices"):
        verify()
    ck = deepcopy(original)
    ck["history"][0]["passed_gauges"] = 3
    with pytest.raises(ValueError, match="ranking"):
        verify()
    ck = deepcopy(original)
    ck["validation_history"][0]["location_id"] = "changed"
    with pytest.raises(ValueError, match="gauges"):
        verify()
    ck = deepcopy(original)
    for row in ck["validation_history"]:
        row["location_id"] += "wrong"
    with pytest.raises(ValueError, match="gauges"):
        verify()
    ck = deepcopy(original)
    ck["passes"].pop()
    with pytest.raises(ValueError, match="pass history"):
        verify()
    ck = deepcopy(original)
    ck["history"][-1]["pass_count"] += 1
    with pytest.raises(ValueError, match="pass history"):
        verify()
    ck = deepcopy(original)
    ck["best_epoch"] = 3
    ck["best_loss"] = 0.11
    best = dict(best, epoch=3, validation_loss=0.11)
    with pytest.raises(ValueError, match="best validation"):
        verify()
    del ck["selection"]
    with pytest.raises(ValueError, match="selection rule"):
        verify()
