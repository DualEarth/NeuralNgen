import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen import Config, NgenLSTM
from neuralngen.dataset import dataset_class
from neuralngen.dataset.batches import batches
from neuralngen.dataset.camelsus import load_camels_us_attributes
from neuralngen.dataset.normalization import (
    apply_scalers,
    compute_scalers,
    convert_cms_to_mmhr,
    inverse_scale,
    runoff_mmday_to_cms,
    runoff_mmhr_to_cms,
)
from neuralngen.training.train import build_trainer
from neuralngen.validate import evaluate, validate_epoch
from neuralngen.validate.validate import validate


@pytest.mark.parametrize("hourly", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("gap", [False, True])
def test_schedules(data, hourly, persistent, gap):
    cfg = data(hourly, gap, persistent_state=persistent)
    ds = dataset_class(cfg)(cfg, period="validation", do_load_scalers=False)
    assert len(ds.dates) == (24 if hourly else 10)
    model = NgenLSTM.from_config(cfg)
    for batch in batches(ds, "spatial", persistent=persistent):
        rows = batch["x_info"]
        assert len({r["gauge_id"] for r in rows}) == len(rows)
        assert all(r["dates"].equals(rows[0]["dates"]) for r in rows)
    for batch in batches(ds, "temporal", persistent=persistent):
        assert len({r["gauge_id"] for r in batch["x_info"]}) == 1
    a, p = evaluate(model, ds, mode="spatial")
    b, q = evaluate(model, ds, mode="temporal")
    pd.testing.assert_frame_equal(p, q, atol=1e-5, rtol=1e-5)
    pd.testing.assert_frame_equal(a, b, atol=1e-5, rtol=1e-5)
    assert not p.duplicated(["basin", "date"]).any()
    n = len(ds.dates) - 2
    assert a.n_predictions.tolist() == [n - (3 if gap else 0), n, n]
    assert a.n_obs.tolist() == [n - (4 if gap else 0), n, n]
    if not hourly:
        np.testing.assert_allclose(
            p.observed_cfs, p.date.dt.day.where(p.observed.notna()), rtol=1e-5
        )
    if persistent:
        with torch.no_grad():
            for basin in ds.basins:
                for start, end in ds.segments[basin]:
                    full = ds._load_window(basin, start, end)
                    out = model(full["x_d"][None], full["x_s"][None])["y_hat"][0, 2:, 0]
                    subset = p[(p.basin == basin) & p.date.isin(ds.dates[start:end])]
                    np.testing.assert_allclose(out, subset.predicted, atol=1e-6)


@pytest.mark.parametrize(
    "mode,persistent,hourly",
    [
        ("spatial", True, False),
        ("temporal", False, True),
        ("temporal", True, False),
        ("spatial", False, True),
    ],
)
def test_training_and_validation(data, mode, persistent, hourly):
    c = data(
        hourly,
        True,
        batch_mode=mode,
        persistent_state=persistent,
        variogram_weight=0.1 if mode == "spatial" else 0,
        fdc_weight=0.1,
    )
    trainer = build_trainer(c)
    original = trainer.model.head.weight.detach().clone()
    trainer.train()
    assert not torch.equal(original, trainer.model.head.weight)
    path = trainer.run_dir / "model_epoch001.pt"
    expected = validate_epoch(trainer.model, c, dataset=trainer.validation_dataset)
    metrics, _p = validate(
        None, path, mode="temporal" if mode == "spatial" else "spatial"
    )
    np.testing.assert_allclose(metrics.nse, list(expected.values()), atol=1e-5)
    assert validate(None, path, period="test")[1].date.min() >= c.test_start_date
    other = build_trainer(c)
    assert torch.equal(original, other.model.head.weight)
    other.resume(path)
    assert other.start_epoch == 2
    assert torch.equal(trainer.model.head.weight, other.model.head.weight)


def test_config_and_splits(data, tmp_path):
    c = data()
    c.validate()
    with pytest.raises(ValueError, match="Overlapping"):
        Config(dict(c.as_dict(), test_start_date=c.train_start_date)).validate()
    with pytest.raises(ValueError, match="Variogram"):
        Config(dict(c.as_dict(), batch_mode="temporal", variogram_weight=1)).validate()
    path = tmp_path / "nested.yml"
    Config({"nested": {"data_dir": tmp_path}, "some_date": [c.test_start_date]}).dump(
        path
    )
    assert Config(path).nested.data_dir == tmp_path
    assert Config(path).some_date == [c.test_start_date]


def test_units_scalers():
    assert convert_cms_to_mmhr(1, 1) == 3.6
    assert runoff_mmhr_to_cms(1, 3.6) == 1
    assert runoff_mmday_to_cms(1, 86.4) == 1
    with pytest.raises(ValueError):
        runoff_mmday_to_cms(1, 0)
    values = pd.DataFrame({"x": [1.0, 1.0, 3.0]})
    stats = compute_scalers([values.iloc[:2]], ["x"])
    pd.testing.assert_frame_equal(
        inverse_scale(apply_scalers(values, stats), stats), values
    )


def test_missing_coverage(data):
    c = data(sequence_length=10)
    ds = dataset_class(c)(c, period="validation", do_load_scalers=False)
    scores, rows = evaluate(NgenLSTM.from_config(c), ds)
    assert rows.empty and len(scores) == 3 and scores.nse.isna().all()


def test_exact_resume(data):
    cfg = data(epochs=2, dropout=0.25, persistent_state=True, epoch_coverage_factor=2)
    full = build_trainer(cfg)
    full.train()
    resumed = build_trainer(cfg)
    resumed.resume(full.run_dir / "model_epoch001.pt")
    resumed.train()
    for x, y in zip(full.model.parameters(), resumed.model.parameters()):
        assert torch.equal(x, y)


def test_stride_and_realignment(data):
    cfg = data(hourly=True, gap=True, batch_sites=3)
    ds = dataset_class(cfg)(cfg, period="validation", do_load_scalers=False)
    stream = list(batches(ds, "spatial", persistent=True))
    assert len(stream[-1]["x_info"]) == 3
    assert len(stream) > 1
    assert sum(
        len(batch["x_info"]) for batch in batches(ds, "temporal", stride=1)
    ) > len(ds)
    with pytest.raises(ValueError, match="stride"):
        list(batches(ds, "temporal", stride=1, persistent=True))


def test_multi_target(data):
    cfg = data()
    ds = dataset_class(cfg)(cfg, period="validation", do_load_scalers=False)
    ds.cfg = Config(dict(cfg.as_dict(), target_variables=["QObs(mm/d)", "other"]))
    for b, values in ds.targets.items():
        ds.targets[b] = np.column_stack([values, np.zeros_like(values)])
    m, p = evaluate(NgenLSTM.from_config(ds.cfg), ds)
    assert len(m) == 6
    assert m[m.target == "other"].nse.isna().all()
    assert p[p.target == "other"].predicted_cfs.isna().all()


def test_persistent_entrypoint(data):
    from neuralngen.training import BasinChronoInterleaveSampler, PersistentTrainer

    cfg = data(gap=True, persistent_state=False)
    trainer = PersistentTrainer(cfg, NgenLSTM.from_config(cfg), dataset_class(cfg))
    assert trainer.persistent and not cfg.persistent_state
    trainer.train()
    assert (trainer.run_dir / "validation_epoch001.csv").exists()
    sampler = BasinChronoInterleaveSampler(
        {"empty": [], "active": [(1, 0), (1, 2), (1, 4)]}, 2
    )
    assert len(sampler) == len(list(sampler)) == 2


def test_duplicate_camels_gauge_ids(tmp_path):
    folder = tmp_path / "camels_attributes_v2.0"
    folder.mkdir()
    (folder / "camels_topo.txt").write_text(
        "gauge_id;elev_mean\n01013500;1\n01013500;2\n"
    )
    with pytest.raises(ValueError, match="Duplicate gauge_id.*camels_topo"):
        load_camels_us_attributes(tmp_path, ["01013500"], ["elev_mean"])


@pytest.mark.parametrize(
    ("key", "new_value"),
    [
        ("dropout", 0.7),
        ("clip_gradient_norm", 2.0),
        ("residual_loss", "rmse"),
        ("fdc_weight", 0.5),
        ("epoch_coverage_factor", 3),
    ],
)
def test_resume_rejects_changed_training_recipe(data, key, new_value):
    cfg = data()
    source = build_trainer(cfg)
    source.train()
    other = build_trainer(Config({**cfg.as_dict(), key: new_value}))
    with pytest.raises(ValueError, match=key):
        other.resume(source.run_dir / "model_epoch001.pt")


def test_resume_checks_paired_weights_and_order_but_accepts_previous_sidecars(data):
    cfg = data(epochs=2)
    source = build_trainer(cfg)
    source.train()
    one = source.run_dir / "model_epoch001.pt"
    other = build_trainer(cfg)
    other.train_dataset.basins.reverse()
    with pytest.raises(ValueError, match="basins"):
        other.resume(one)
    other.train_dataset.basins.reverse()
    original = one.read_bytes()
    one.write_bytes((source.run_dir / "model_epoch002.pt").read_bytes())
    with pytest.raises(ValueError, match="optimizer sidecar"):
        other.resume(one)
    one.write_bytes(original)
    path = one.with_suffix(".state.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    del state["weight_sha256"], state["train_basins"]
    torch.save(state, path)
    other.resume(one)
    assert other.start_epoch == 2
