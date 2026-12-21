"""Adapt a selected OWP model to two nested gauges without losing the baseline."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.__main__ import main
from neuralngen.distributed.data import load_study
from neuralngen.distributed.fabric import write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import DistributedLSTM, evaluate, train


def _json(path):
    return json.loads(path.read_text())


def _latest(run):
    return torch.load(run / "latest.pt", weights_only=True, map_location="cpu")


@pytest.fixture
def case(tmp_path):
    write_example_gpkg(tmp_path / "basin.gpkg")
    t = np.arange(16)
    dates = pd.date_range("2020-01-01", periods=len(t), freq="h")
    pd.concat(
        pd.DataFrame(
            {
                "time": dates,
                "divide_id": f"cat-{i}",
                "APCP_surface": i + t % 4,
                "TMP_2maboveground": 281 + i + t / 10,
            }
        )
        for i in (1, 2, 3)
    ).to_csv(tmp_path / "weather.csv", index=False)
    pd.concat(
        pd.DataFrame({"time": dates, "location_id": key, "discharge_m3s": q})
        for key, q in [("wb-3", 1 + t * 0.2), ("nex-3", 0.5 + t * 0.04)]
    ).drop(index=5).to_csv(tmp_path / "flow.csv", index=False)
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            {
                "fabric": "basin.gpkg",
                "outlet": "wb-3",
                "forcings": "weather.csv",
                "observations": "flow.csv",
                "train_start": str(dates[2]),
                "validation_start": str(dates[10]),
                "test_start": str(dates[14]),
            }
        )
    )
    return path


@pytest.fixture
def parent(tmp_path):
    # Different hidden size and all four scaler buffers distinguish this
    # imported model from a fresh fit on the target basin.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = OWPLSTM([1, 282, 350, 180], [2, 3, 100, 80], 0.3, 0.5, hidden_size=7)
    with torch.no_grad():
        model.network.head.bias.fill_(0.6)
    path = model.export_owp(tmp_path / "parent", epoch=7)
    metadata = {
        "epoch": 7,
        "fit_signature": "a" * 64,
        "training_attribute_ranges": {"elev_mean": [1, 2], "slope_mean": [3, 4]},
        "earliest_test_utc": "2020-01-01T10:00:00Z",
    }
    metadata["selection_sha256"] = model.selection_digest(metadata)
    path.with_name("selection.json").write_text(json.dumps(metadata))
    return path


def test_cli_fine_tune_keeps_source_scalers_but_uses_target_gauge_weights(
    parent, case, tmp_path
):
    study = load_study(case)
    model = OWPLSTM.from_owp(parent)
    original = {p: p.read_bytes() for p in parent.parent.rglob("*") if p.is_file()}
    run = tmp_path / "adapted"
    main(["train", str(case), str(run), "--fine-tune", str(parent), "--epochs", "5"])
    info = _json(run / "study.json")
    assert info["hidden_size"] == 7
    assert info["fine_tune"]["source_epoch"] == 7
    assert (
        info["fine_tune"]["source_selection_sha256"]
        == _json(parent.with_name("selection.json"))["selection_sha256"]
    )
    assert len(info["gauges"]) == 2
    np.testing.assert_allclose(info["gauge_scales_m3s"], study.gauge_scales())
    assert not torch.equal(study.gauge_scales(), study.gauge_scales(model.output_std))

    history = pd.read_csv(run / "history.csv")
    assert history.epoch.tolist() == list(range(6))
    assert history.updates.tolist() == [0, 1, 1, 1, 1, 1]
    np.testing.assert_allclose(history.learning_rate, [0, 1e-4, 1e-4, 8e-5, 8e-5, 5e-5])
    baseline = run / "epoch-000"
    frozen = OWPLSTM.from_owp(baseline / "config.yml")
    assert frozen.digest() == model.digest()
    assert (
        _json(baseline / "selection.json")["training_attribute_ranges"]
        == _json(parent.with_name("selection.json"))["training_attribute_ranges"]
    )
    assert frozen.earliest_test_utc == "2020-01-01T14:00:00Z"
    expected = evaluate(DistributedLSTM(model, study.domain), study)
    saved = pd.read_csv(baseline / "validation_predictions.csv")
    np.testing.assert_allclose(saved.predicted_m3s, expected.series.predicted_m3s)
    latest = _latest(run)["model"]
    for key, value in model.named_buffers():
        assert torch.equal(latest[key], value)
    assert not torch.equal(latest["network.head.weight"], model.network.head.weight)
    assert not torch.equal(
        latest["network.lstm.weight_ih_l0"], model.network.lstm.weight_ih_l0
    )
    best = _json(run / "best.json")
    assert best["epoch"] == history.validation_loss.idxmin()
    selection = _json((run / best["config"]).with_name("selection.json"))
    assert selection["fine_tune_epoch"] == best["epoch"]
    assert selection["fine_tune"] == info["fine_tune"]
    assert selection["validation_median_nse"] == pytest.approx(
        history.median_nse[best["epoch"]]
    )
    assert {
        p: p.read_bytes() for p in parent.parent.rglob("*") if p.is_file()
    } == original


def test_baseline_wins_and_recovers_after_resume(parent, case, tmp_path):
    study = load_study(case)
    model = OWPLSTM.from_owp(parent)
    # Make the frozen parent a perfect validation oracle while leaving the
    # training labels untouched, so optimization still changes the weights.
    rows = evaluate(DistributedLSTM(model, study.domain), study).series
    for i, gauge in enumerate(study.gauges):
        values = rows.loc[rows.location_id == gauge.location_id, "predicted_m3s"]
        study.observed[i, study.validation] = torch.tensor(values.to_numpy())
    full, split = tmp_path / "full", tmp_path / "split"
    train(study, full, fine_tune=parent, epochs=2)
    selected = train(study, split, fine_tune=parent, epochs=1)
    assert selected.parent.name == "epoch-000"
    metrics = selected.with_name("validation_metrics.csv")
    reference = metrics.read_bytes()
    metrics.unlink()
    (split / "best.json").unlink()
    moved = parent.parent.rename(tmp_path / "moved") / parent.name
    config = train(study, split, fine_tune=moved, epochs=2, resume=True)
    assert config == selected and metrics.read_bytes() == reference
    assert OWPLSTM.from_owp(config).digest() == model.digest()
    assert _json(split / "best.json")["epoch"] == 0
    assert _json(config.with_name("selection.json"))["epoch"] == 7
    a, b = _latest(full), _latest(split)
    assert a["best_loss"] == b["best_loss"] == 0
    assert [r["epoch"] for r in b["history"]] == [0, 1, 2]
    assert len(b["validation_history"]) == 6
    for key in ("model", "best_model", "optimizer", "rng"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_resume_before_baseline_cannot_skip_the_frozen_parent(
    parent, case, tmp_path, monkeypatch
):
    study = load_study(case)
    run = tmp_path / "interrupted"
    with pytest.raises(ValueError, match="one study"):
        train([study, study], run, fine_tune=parent, epochs=1)

    def interrupt(*args):
        raise OSError("interrupted during baseline")

    with monkeypatch.context() as patch:
        patch.setattr(training._Region, "validation", interrupt)
        with pytest.raises(OSError, match="baseline"):
            train(study, run, fine_tune=parent, epochs=1)
    checkpoint = _latest(run)
    assert checkpoint["best_epoch"] is None and not checkpoint["optimizer"]["state"]
    train(study, run, fine_tune=parent, epochs=1, resume=True)
    history = pd.read_csv(run / "history.csv")
    assert history.epoch.tolist() == [0, 1]
    assert (run / "epoch-000" / "validation_metrics.csv").is_file()


@pytest.mark.parametrize("issue", ["missing", "legacy", "tamper", "late", "naive"])
def test_fine_tune_requires_a_verified_validation_cutoff(parent, case, tmp_path, issue):
    model = OWPLSTM.from_owp(parent)
    record = parent.with_name("selection.json")
    fields = _json(record)
    if issue == "missing":
        record.unlink()
    else:
        fields.pop("selection_sha256")
        if issue in {"late", "naive"}:
            fields["earliest_test_utc"] = (
                "2020-01-01T11:00:00Z" if issue == "late" else "2020-01-01T10:00:00"
            )
            fields["selection_sha256"] = model.selection_digest(fields)
        if issue == "tamper":
            fields["selection_sha256"] = "invalid"
        record.write_text(json.dumps(fields))
    run = tmp_path / "invalid"
    with pytest.raises(ValueError, match="selection|overlaps|cutoff"):
        train(load_study(case), run, fine_tune=parent, epochs=1)
    assert not run.exists()


def test_resume_rejects_a_different_or_missing_parent(parent, case, tmp_path):
    study = load_study(case)
    run = tmp_path / "adapted"
    train(study, run, fine_tune=parent, epochs=1)
    old = (run / "latest.pt").read_bytes()
    # Identical tensors with different selection provenance still represent
    # a different experiment.
    model = OWPLSTM.from_owp(parent)
    record = parent.with_name("selection.json")
    fields = _json(record)
    fields.pop("selection_sha256")
    fields["fit_signature"] = "b" * 64
    fields["selection_sha256"] = model.selection_digest(fields)
    record.write_text(json.dumps(fields))
    for source in (None, parent):
        with pytest.raises(ValueError, match="changed"):
            train(study, run, fine_tune=source, epochs=2, resume=True)
    assert old == (run / "latest.pt").read_bytes()


def test_cuda_test_requires_available_device(case, parent, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    run = tmp_path / "out"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        main(["test", str(case), str(parent), str(run), "--device", "cuda"])
    assert not run.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_fine_tune_and_test_on_nested_gauges(case, parent, tmp_path):
    pytest.importorskip("cuda.bindings")
    study = load_study(case)
    run = tmp_path / "adapted"
    config = train(study, run, fine_tune=parent, epochs=1, device="cuda")
    assert _json(run / "study.json")["routing_device"].startswith("cuda:")
    baseline = OWPLSTM.from_owp(run / "epoch-000/config.yml")
    assert baseline.digest() == OWPLSTM.from_owp(parent).digest()
    for device in ("cuda", "cpu"):
        main(
            ["test", str(case), str(config), str(tmp_path / device), "--device", device]
        )
    for name in ("metrics.csv", "predictions.csv", "divides.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / "cpu" / name),
            pd.read_csv(tmp_path / "cuda" / name),
            atol=1e-9,
            rtol=1e-9,
        )
