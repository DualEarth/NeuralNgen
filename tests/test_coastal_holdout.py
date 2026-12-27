"""CPU replay and leakage checks for spatial transfer from a frozen OWP export."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.data import Study, load_study
from neuralngen.distributed.fabric import write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM


@pytest.fixture
def holdout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_coastal_holdout

    return verify_coastal_holdout


def test_coastal_clock(holdout):
    hours = np.diff(holdout.CLOCK) / np.timedelta64(1, "h")
    assert list(hours) == [720, 35064, 8760, 5856]


@pytest.fixture
def inputs(tmp_path, holdout, monkeypatch):
    dates = pd.date_range("2020-01-01", periods=17, freq="h")
    edges = dates[[0, 3, 9, 12, 16]]
    monkeypatch.setattr(holdout, "CLOCK", edges)
    monkeypatch.setattr(training, "CHUNK_HOURS", 4)
    run = tmp_path / "run"
    model = OWPLSTM([0, 280, 300, 10], [1, 10, 200, 15], 0.1, 0.1, hidden_size=2)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.network.lstm.weight_ih_l0[4, 0] = 1
        model.network.head.weight[0, 0] = 1
    config = model.export_owp(run / "epoch-001")
    selection = {
        "epoch": 1,
        "fit_signature": "a" * 64,
        "earliest_test_utc": edges[3].isoformat() + "Z",
    }
    selection["selection_sha256"] = model.selection_digest(selection)
    config.with_name("selection.json").write_text(json.dumps(selection))
    best = {"epoch": 1, "config": "epoch-001/config.yml"}
    (run / "best.json").write_text(json.dumps(best))
    keys = ("train_start", "validation_start", "test_start")
    splits = dict(zip(keys, map(str, edges[1:4])))
    network = {
        "divide_ids": ["cat-4"],
        "reach_ids": ["wb-4"],
        "nexus_ids": ["tnx-4"],
    }
    source = {
        "basins": [{"network": network, "gauges": [{"location_id": "wb-4"}]}],
        "fingerprint": selection["fit_signature"],
        "start_utc": str(edges[0]),
        **splits,
    }
    (run / "study.json").write_text(json.dumps(source))

    write_example_gpkg(tmp_path / "fabric.gpkg")
    hour = np.arange(16)
    weather = pd.DataFrame(
        {
            "time": dates[:-1],
            "APCP_surface": (hour % 5 == 2).astype(float),
            "TMP_2maboveground": 280,
        }
    )
    pd.concat([weather.assign(divide_id=f"cat-{i}") for i in (1, 2, 3)]).to_csv(
        tmp_path / "forcing.csv", index=False
    )
    flow = hour.astype(float)
    flow[[4, 9, 10, 11]] = np.nan
    flow[12:] = 1
    obs = pd.DataFrame({"time": dates[:-1], "discharge_m3s": flow})
    pd.concat([obs.assign(location_id=g) for g in ("nex-3", "wb-3")]).to_csv(
        tmp_path / "observations.csv", index=False
    )
    crosswalk = {
        "00000001": {"location_id": "nex-3"},
        "00000002": {"location_id": "wb-3"},
    }
    (tmp_path / "observations.json").write_text(json.dumps({"gauges": crosswalk}))
    case = tmp_path / "case.json"
    manifest = {
        "fabric": "fabric.gpkg",
        "outlet": "wb-3",
        "forcings": "forcing.csv",
        "observations": "observations.csv",
        **splits,
    }
    case.write_text(json.dumps(manifest))
    return run, case, tmp_path / "results"


def test_frozen_replay_matches_continuous_forward_pass(holdout, inputs, monkeypatch):
    run, case, output = inputs

    def fail(*args, **kwargs):
        pytest.fail("Fitting or target normalization during spatial evaluation")

    monkeypatch.setattr(training, "train", fail)
    monkeypatch.setattr(Study, "_training_depths", fail)
    args = ["--run", str(run), "--case", str(case), "--output", str(output)]
    args.extend(["--device", "cpu"])
    holdout.main(args)
    study = load_study(case)
    model = OWPLSTM.from_owp(run / "epoch-001/config.yml")
    with torch.no_grad():
        system = training.DistributedLSTM(model, study.domain).eval()
        full = system(study.domain.forcing)
        expected = study.gauge_discharge(full.discharge_m3s).numpy()

    series = pd.read_csv(output / "predictions.csv", parse_dates=["time"])
    for gauge, prediction in zip(study.gauges, expected):
        part = series.loc[series.location_id == gauge.location_id]
        assert part.time.tolist() == list(study.domain.times[3:])
        np.testing.assert_allclose(part.predicted_m3s, prediction[3:], atol=1e-7)
        assert part.balance_m3.abs().max() < 1e-8
    metrics = pd.read_csv(output / "metrics.csv", dtype={"usgs_id": str})
    assert len(metrics) == 8
    assert set(metrics.area_km2) == {30, 45}
    rows = metrics[metrics.location_id == "wb-3"].set_index("period")
    assert set(rows.usgs_id) == {"00000002"}
    assert rows.hours.to_dict() == {"full": 13, "train": 6, "validation": 3, "test": 4}
    assert rows.loc["validation", "status"] == "missing"
    assert rows.loc["test", "status"] == "constant"
    assert rows.loc[["test", "validation"], "nse"].isna().all()
    full = rows.loc["full"]
    paired = series[series.location_id == "wb-3"].dropna()
    y, q = paired.observed_m3s, paired.predicted_m3s
    assert full.valid == len(y) == 9
    assert full.coverage_pct == pytest.approx(900 / 13)
    nse = 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert full.nse == pytest.approx(nse)
    assert full.rmse_m3s == pytest.approx(np.sqrt(((q - y) ** 2).mean()))
    assert full.bias_m3s == pytest.approx((q - y).mean())
    assert full.observed_peak_m3s == y.max()
    assert full.predicted_peak_m3s == pytest.approx(q.max())
    record = json.loads((output / "provenance.json").read_text())
    assert record["model_sha256"] == model.digest().hex()
    assert record["spinup_hours"] == 3 and record["scored_hours"] == 13
    assert str(case) in record["input_sha256"]
    assert record["output_sha256"] == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("metrics.csv", "predictions.csv")
    }
    with pytest.raises(FileExistsError):
        holdout.main(args)

    observations = case.with_name("observations.csv")
    obs = pd.read_csv(observations)
    obs["discharge_m3s"] = 200
    obs.to_csv(observations, index=False)
    changed = output.with_name("changed")
    holdout.verify(run, case, changed, "cpu")
    second = pd.read_csv(changed / "predictions.csv")
    np.testing.assert_array_equal(series.predicted_m3s, second.predicted_m3s)
    assert set(second.observed_m3s) == {200}


@pytest.mark.parametrize(
    "field,key",
    [
        ("divide_ids", "cat-1"),
        ("reach_ids", "wb-2"),
        ("nexus_ids", "nex-3"),
        ("gauges", "wb-3"),
        ("fingerprint", "wrong"),
        ("test_start", "2020-01-01 15:00:00"),
    ],
)
def test_overlap_or_wrong_source_fails_before_inference(
    holdout, inputs, field, key, monkeypatch
):
    run, case, output = inputs
    path = run / "study.json"
    source = json.loads(path.read_text())
    basin = source["basins"][0]
    if field == "gauges":
        basin["gauges"][0]["location_id"] = key
    elif field in source:
        source[field] = key
    else:
        basin["network"][field] = [key]
    path.write_text(json.dumps(source))
    monkeypatch.setattr(
        holdout, "_predict", lambda *args: pytest.fail("Inference started")
    )
    with pytest.raises(ValueError, match="Spatial overlap|study.json|UTC calendar"):
        holdout.verify(run, case, output, "cpu")
    assert not output.exists()


def test_verify_rejects_a_valid_bundle_from_a_losing_epoch(holdout, inputs):
    """The same source fingerprint is present on every candidate."""
    run, case, output = inputs
    metadata = holdout._json(run / "study.json")
    metadata["epoch_exports"] = "all"
    (run / "study.json").write_text(json.dumps(metadata))
    best = holdout._json(run / "best.json")
    config = run / best["config"]
    model = OWPLSTM.from_owp(config)
    selection = holdout._json(config.parent / "selection.json")
    del selection["selection_sha256"]
    selection["validation_loss"] = 0.7
    selection["selection_sha256"] = model.selection_digest(selection)
    (config.parent / "selection.json").write_text(json.dumps(selection))
    best["validation_loss"] = 0.7
    (run / "best.json").write_text(json.dumps(best))
    history = [
        {"epoch": 1, "validation_loss": 0.7},
        {"epoch": 2, "validation_loss": 0.4},
    ]
    pd.DataFrame(history).to_csv(run / "history.csv", index=False)
    torch.save(
        {
            "epoch": 2,
            "history": history,
            "fingerprint": metadata["fingerprint"],
            "best_epoch": 2,
            "best_loss": 0.4,
            "best_model": model.state_dict(),
        },
        run / "latest.pt",
    )
    with pytest.raises(ValueError, match="best validation"):
        holdout.verify(run, case, output, "cpu")
    assert not output.exists()
