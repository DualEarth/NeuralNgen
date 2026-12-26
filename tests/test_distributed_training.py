import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed.data import load_domain, load_study
from neuralngen.distributed.fabric import write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import DistributedLSTM, evaluate, train


@pytest.fixture
def case(tmp_path):
    write_example_gpkg(tmp_path / "fabric.gpkg")
    dates = pd.date_range("2020-02-29 22:00", periods=18, freq="h")
    forcings = []
    for site in [3, 1, 2]:
        forcings.append(
            pd.DataFrame(
                {
                    "divide_id": f"cat-{site}",
                    "time": dates,
                    "APCP_surface": np.arange(18) * 0.2 + site,
                    "TMP_2maboveground": 280 + site,
                }
            )
        )
    pd.concat(forcings).to_csv(tmp_path / "forcing.csv", index=False)
    pd.DataFrame(
        {"location_id": "wb-3", "time": dates, "discharge_m3s": np.arange(18) * 0.4 + 1}
    ).drop(index=5).to_csv(tmp_path / "gauge.csv", index=False)
    cfg = tmp_path / "case.json"
    cfg.write_text(
        json.dumps(
            {
                "fabric": "fabric.gpkg",
                "forcings": "forcing.csv",
                "observations": "gauge.csv",
                "train_start": str(dates[2]),
                "validation_start": str(dates[10]),
                "test_start": str(dates[14]),
            }
        )
    )
    return cfg


def test_exact_join_and_training_only_scalers(case):
    study = load_study(case)
    assert len(study.gauges) == 1
    assert study.gauges[0].faces == (2,)
    assert study.observed[0, 5].isnan()
    assert study.domain.forcing[:, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert study.domain.attributes[:, 0].tolist() == [510.0, 320.0, 215.0]
    assert study.observed_depth()[0, 0] == pytest.approx(3.6 / 45)
    model = study.new_model()
    scales = study.gauge_scales()
    study.observed[:, 10:] += 1e4
    study.domain.forcing[:, 10:] += 150
    after = study.new_model()
    assert torch.equal(model.input_mean, after.input_mean)
    assert torch.equal(model.input_std, after.input_std)
    assert torch.equal(model.output_std, after.output_std)
    assert torch.equal(scales, study.gauge_scales())


def test_outlet_only_backpropagates_into_both_tributaries(case):
    study = load_study(case)
    m = DistributedLSTM(study.new_model(), study.domain)
    with torch.no_grad():
        m.local.network.head.bias.fill_(1.0)
    x = study.domain.forcing[:, :10].clone().requires_grad_()
    out = m(x)
    out.discharge_m3s[-1, -1].backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad.abs().sum((1, 2)) > 0).all()
    assert m.local.network.lstm.weight_ih_l0.grad.abs().max() > 0
    assert out.residual_m3.abs().max() < 1e-8


def test_train_resume_and_replay(case, tmp_path):
    study = load_study(case)
    full = train(study, tmp_path / "original", epochs=2)
    train(study, tmp_path / "resume", epochs=1)
    resumed = train(study, tmp_path / "resume", epochs=2, resume=True)
    a, b = [
        torch.load(tmp_path / f / "latest.pt", map_location="cpu", weights_only=True)
        for f in ["original", "resume"]
    ]
    for k, v in a["model"].items():
        assert torch.equal(b["model"][k], v)
    assert full.parent.name == resumed.parent.name
    system = DistributedLSTM(OWPLSTM.from_owp(resumed), study.domain)
    metrics, series, _ = evaluate(system, study)
    expected = pd.read_csv(full.parent / "validation_predictions.csv")
    np.testing.assert_allclose(series.predicted_m3s, expected.predicted_m3s)
    assert metrics.valid.tolist() == [4]
    _, test, _ = evaluate(system, study, "test")
    assert test.time.min() > series.time.max()
    study.observed[0, 2] += 1
    with pytest.raises(ValueError, match="changed"):
        train(study, tmp_path / "resume", epochs=3, resume=True)


def test_split_evaluation_equals_continuous_inference(case):
    study = load_study(case)
    m = DistributedLSTM(study.new_model(), study.domain).eval()
    with torch.no_grad():
        series = m(study.domain.forcing).discharge_m3s
    _, pred, _ = evaluate(m, study, "validation")
    np.testing.assert_allclose(
        pred.predicted_m3s, series[-1, study.validation], rtol=1e-6
    )


def test_inference_without_gauges_or_dates(case):
    cfg = json.loads(case.read_text())
    case.write_text(json.dumps({k: cfg[k] for k in ("fabric", "forcings")}))
    assert len(load_domain(case).times) == 18
    with pytest.raises(ValueError, match="Training requires"):
        load_study(case)


@pytest.mark.parametrize(
    "kind", ["duplicate", "missing", "unknown", "bad_forcing", "bad_flow", "split"]
)
def test_reject_bad_input(case, kind):
    cfg = json.loads(case.read_text())
    file = (
        case.parent
        / cfg["observations" if kind in ("unknown", "bad_flow") else "forcings"]
    )
    rows = pd.read_csv(file)
    if kind == "duplicate":
        rows = pd.concat([rows, rows.iloc[[0]]])
    elif kind == "missing":
        rows = rows.iloc[1:]
    elif kind == "unknown":
        rows.loc[2, "location_id"] = "wb-99"
    elif kind == "bad_forcing":
        rows.loc[0, "APCP_surface"] = -9999
    elif kind == "bad_flow":
        rows.loc[0, "discharge_m3s"] = -1.0
    else:
        cfg["test_start"] = cfg["validation_start"]
        case.write_text(json.dumps(cfg))
    rows.to_csv(file, index=False)
    with pytest.raises(ValueError):
        load_study(case)


@pytest.mark.parametrize(
    "file,column",
    [
        ("forcing.csv", "time"),
        ("forcing.csv", "APCP_surface"),
        ("gauge.csv", "discharge_m3s"),
        ("gauge.csv", "signed_discharge_m3s"),
    ],
)
def test_duplicate_csv_fields_cannot_silently_select_the_wrong_values(
    case, file, column
):
    path = case.parent / file
    data = pd.read_csv(path)
    if column == "signed_discharge_m3s":
        data = data.rename(columns={"discharge_m3s": column})
    second = data[[column]].iloc[::-1].reset_index(drop=True)
    pd.concat([data, second], axis=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate CSV columns"):
        load_study(case)


def test_python_study_cannot_overlap_splits_or_skip_hours(case):
    study = load_study(case)
    for changed in (
        {"train": slice(2, 12)},
        {"test": slice(12, 18)},
        {"validation": slice(10, 14, 2)},
    ):
        with pytest.raises(ValueError, match="ordered"):
            replace(study, **changed)
    clock = pd.date_range("2020-01-01", periods=18, freq="2h")
    with pytest.raises(ValueError, match="continuous"):
        replace(study, domain=replace(study.domain, times=clock))


@pytest.mark.parametrize(
    "stamp",
    [
        "2020-03-01T01:00:00+00:60",
        "2020-03-01 13:00:00+1260",
        "2020-03-01T00:00:00.0000000001Z",
        "00:00",
        "03/01/2020",
        1583020800000000000,
    ],
)
def test_ambiguous_or_malformed_hours_are_not_silently_normalized(stamp):
    from neuralngen.distributed.data import _hours

    with pytest.raises(ValueError):
        _hours([stamp])


def test_mixed_utc_offsets_preserve_absolute_hours_and_detect_duplicates(case):
    cfg = json.loads(case.read_text())
    cfg["train_start"] = "2020-03-01"
    cfg["validation_start"] = "2020-03-01T13:30:00+05:30"
    cfg["test_start"] = "2020-03-01T12:00Z"
    case.write_text(json.dumps(cfg))
    path = case.parent / "gauge.csv"
    rows = pd.read_csv(path)
    rows.loc[2, "time"] = "2020-02-29T19:00:00-0500"
    rows.to_csv(path, index=False)
    study = load_study(case)
    assert study.train == slice(2, 10) and study.test == slice(14, 18)
    assert study.observed[0, 2].item() == pytest.approx(1.8)
    rows.loc[3, "time"] = "2020-03-01T00:00:00Z"
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_study(case)


def test_short_tail_has_proportional_weight():
    from neuralngen.distributed.training import _loss_contribution, _training_windows

    windows = _training_windows(slice(0, 169))
    assert [w.stop - w.start for w in windows] == [84, 85]
    y = torch.arange(338.0, dtype=torch.double).reshape(2, 169)
    y[0, 1:60] = float("nan")
    p = y.nan_to_num() + torch.tensor([[1.0], [2.0]])
    counts = y.isfinite().sum(1, keepdim=True)
    scales = torch.ones((2, 1), dtype=torch.double)
    total = sum(_loss_contribution(p[:, w], y[:, w], scales, counts) for w in windows)
    assert total == pytest.approx(2.5)


def test_constant_decimal_is_not_a_gauge_score():
    from neuralngen.utils.performance_measures import nse

    assert np.isnan(nse(np.full(36, 0.1), np.full(36, 0.15)))


def test_bmi_area_and_date_mismatches_are_fatal(case, tmp_path):
    from neuralngen.distributed.deployment import route_native

    domain = load_domain(case)
    out = tmp_path / "outputs"
    out.mkdir()
    for i, name in enumerate(domain.network.divide_ids):
        dates = domain.times
        rows = pd.DataFrame(
            {
                "Time": dates,
                "Time Step": range(len(dates)),
                "land_surface_water__runoff_depth": 0.001,
                "land_surface_water__runoff_volume_flux": domain.network.area_km2[i]
                / 3.6,
            }
        )
        csv = out / f"{name}.csv"
        rows.to_csv(csv, index=False)
    depth, result = route_native(domain, out)
    assert torch.equal(depth, torch.ones_like(depth))
    assert result.residual.abs().max() < 1e-8
    rows.iloc[:-1].to_csv(csv, index=False)
    with pytest.raises(ValueError, match="misaligned"):
        route_native(domain, out)
    rows["land_surface_water__runoff_volume_flux"] *= 2
    rows.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="area"):
        route_native(domain, out)


def test_flat_terminal_reach_requires_an_outfall(case):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(case.parent / "fabric.gpkg")) as db, db:
        db.execute('UPDATE "flowpath-attributes" SET So=0 WHERE id=?', ("wb-3",))
    with pytest.raises(ValueError, match="terminal"):
        load_domain(case)


@pytest.mark.parametrize("site", ["first_window", "export", "metrics", "pointer"])
def test_interrupted_publication_recovers_identical_model(
    case, tmp_path, monkeypatch, site
):
    from neuralngen.distributed import training

    study = load_study(case)
    expected = train(study, tmp_path / "reference", epochs=1)
    interrupted = tmp_path / "interrupted"
    rng = torch.get_rng_state()

    def fail(*args, **kwargs):
        raise OSError("simulated interruption")

    with monkeypatch.context() as m:
        if site == "first_window":
            m.setattr(training, "train_epoch", fail)
        elif site == "export":
            m.setattr(OWPLSTM, "export_owp", fail)
        elif site == "metrics":
            m.setattr(training, "_write_csv", fail)
        else:
            write = training._write_json

            def interrupt_pointer(path, values):
                if path.name == "best.json":
                    fail()
                write(path, values)

            m.setattr(training, "_write_json", interrupt_pointer)
        with pytest.raises(OSError, match="interruption"):
            train(study, interrupted, epochs=1)

    if site != "first_window":
        monkeypatch.setattr(training, "train_epoch", fail)
    resumed = train(study, interrupted, epochs=1, resume=True)
    assert torch.equal(torch.get_rng_state(), rng)
    assert json.loads((interrupted / "best.json").read_text())["epoch"] == 1
    assert len(pd.read_csv(interrupted / "history.csv")) == 1
    for file in [
        "validation_metrics.csv",
        "validation_predictions.csv",
        "validation_divides.csv",
    ]:
        assert (resumed.parent / file).read_bytes() == (
            expected.parent / file
        ).read_bytes()
    state = OWPLSTM.from_owp(expected).state_dict()
    for key, tensor in OWPLSTM.from_owp(resumed).state_dict().items():
        assert torch.equal(tensor, state[key])


def test_resume_detects_unrelated_bundle_and_preserves_it(case, tmp_path):
    study = load_study(case)
    run = tmp_path / "run"
    config = train(study, run, epochs=1)
    model = config.parent / "model_epoch001.pt"
    weights = torch.load(model, map_location="cpu", weights_only=True)
    weights["lstm.bias_ih_l0"] += 1
    torch.save(weights, model)
    snapshot = model.read_bytes()
    with pytest.raises(ValueError, match="disagrees"):
        OWPLSTM.from_owp(config)
    with pytest.raises(ValueError, match="disagrees"):
        train(study, run, epochs=2, resume=True)
    assert snapshot == model.read_bytes()


def test_resume_rejects_matching_weights_from_a_different_validation_run(
    case, tmp_path
):
    from shutil import copytree

    study = load_study(case)
    run = tmp_path / "run"
    selected = train(study, run, epochs=1)
    different = load_study(case)
    different.observed[:, different.validation] += 50
    other = train(different, tmp_path / "other", epochs=1)
    assert OWPLSTM.from_owp(selected).digest() == OWPLSTM.from_owp(other).digest()
    selected.parent.rename(tmp_path / "saved")
    copytree(other.parent, selected.parent)
    record = selected.parent / "selection.json"
    before = record.read_bytes()
    with pytest.raises(ValueError, match="disagrees"):
        train(study, run, epochs=1, resume=True)
    assert record.read_bytes() == before


def test_checkpoint_writes_do_not_follow_stale_links(case, tmp_path):
    study = load_study(case)
    run = tmp_path / "run"
    selected = train(study, run, epochs=1)
    other = tmp_path / "other.csv"
    other.write_text("unrelated data")
    try:
        (run / ".history.csv.pending").symlink_to(other)
    except (NotImplementedError, OSError):
        pytest.skip("Creating symbolic links is unavailable on this host")
    train(study, run, epochs=1, resume=True)
    assert other.read_text() == "unrelated data"
    folder = selected.parent
    moved = folder.rename(tmp_path / "moved")
    folder.symlink_to(moved, target_is_directory=True)
    with pytest.raises(FileExistsError, match="linked model directory"):
        train(study, run, epochs=1, resume=True)


def test_resume_signature_excludes_held_out_test(case, tmp_path):
    study = load_study(case)
    run = tmp_path / "run"
    original = train(study, run, epochs=1)
    study.domain.forcing[:, study.test] += 1
    study.observed[:, study.test] *= 2
    assert original == train(study, run, epochs=1, resume=True)
    study.domain.forcing[:, study.validation] += 1
    with pytest.raises(ValueError, match="changed"):
        train(study, run, epochs=2, resume=True)


def test_validation_recovery_and_resume_remember_actual_backend(
    case, tmp_path, monkeypatch
):
    from neuralngen.distributed import training

    # Exercise the backend selection path even on CI hosts without a compiler.
    monkeypatch.setattr(training, "CHUNK_HOURS", 4)
    availability = iter([True, True, False])
    prepared = []

    def prepare(self):
        prepared.append(next(availability))
        return prepared[-1]

    monkeypatch.setattr(training.SaintVenant, "prepare_training", prepare)
    study = load_study(case)
    run = tmp_path / "run"
    model = train(study, run, epochs=1)
    path = model.parent / "validation_predictions.csv"
    expected = path.rename(path.with_suffix(".old"))
    train(study, run, epochs=1, resume=True)
    assert path.read_bytes() == expected.read_bytes()
    assert prepared == [True, True]

    # The compiler becomes unavailable during continuation. A further restart
    # must start from the actual solver used by the last committed epoch.
    train(study, run, epochs=2, resume=True)
    saved = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    assert saved["compiled"] is False
    assert saved["best_compiled"] == (saved["best_epoch"] == 1)


def test_internal_nexus_observes_both_tributaries_before_local_water(case):
    csv = case.parent / "gauge.csv"
    records = pd.read_csv(csv)
    records["location_id"] = "nex-3"
    records.to_csv(csv, index=False)
    study = load_study(case)
    gauge = study.gauges[0]
    assert gauge.location_id == "nex-3"
    assert gauge.faces == (0, 1)
    assert gauge.area_km2 == pytest.approx(30)
    assert study.observed_depth()[0, 0] == pytest.approx(3.6 / 30)
    q = torch.tensor([[2.0, 3.0], [3.0, -1.0], [40.0, 51.0]], requires_grad=True)
    at_gauge = study.gauge_discharge(q)
    torch.testing.assert_close(at_gauge, torch.tensor([[5.0, 2.0]]))
    at_gauge.sum().backward()
    assert q.grad.tolist() == [[1, 1], [1, 1], [0, 0]]
    system = DistributedLSTM(study.new_model(), study.domain)
    metrics, series, _ = evaluate(system, study)
    assert metrics.location_id.tolist() == ["nex-3"]
    assert set(series.location_id) == {"nex-3"}


def test_terminal_nexus_requires_an_explicit_complete_cut(case):
    csv = case.parent / "gauge.csv"
    records = pd.read_csv(csv)
    records["location_id"] = "tnx-0"
    records.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="terminal nexus"):
        load_study(case)


def test_two_external_faces_form_one_nexus_gauge(case, tmp_path):
    cfg = json.loads(case.read_text())
    cfg["outlet"] = "nex-3"
    case.write_text(json.dumps(cfg))
    csv = case.parent / "gauge.csv"
    records = pd.read_csv(csv)
    records["location_id"] = "nex-3"
    records.to_csv(csv, index=False)
    csv = case.parent / "forcing.csv"
    x = pd.read_csv(csv)
    x.loc[x.divide_id != "cat-3"].to_csv(csv, index=False)
    study = load_study(case)
    assert study.domain.network.downstream == (-1, -1)
    assert study.gauges[0].area_km2 == pytest.approx(30)
    bundle = train(study, tmp_path / "cut", epochs=1)
    system = DistributedLSTM(OWPLSTM.from_owp(bundle), study.domain).eval()
    with torch.no_grad():
        result = system(study.domain.forcing)
        assert result.residual_m3.abs().max() < 1e-8
        q = result.discharge_m3s[:, study.validation].sum(0)
    frame = pd.read_csv(bundle.parent / "validation_predictions.csv")
    np.testing.assert_allclose(frame.predicted_m3s, q, atol=1e-7, rtol=1e-6)


def test_same_face_cannot_be_counted_twice(case):
    cfg = json.loads(case.read_text())
    cfg["outlet"] = "tnx-0"
    case.write_text(json.dumps(cfg))
    csv = case.parent / "gauge.csv"
    records = pd.read_csv(csv)
    pd.concat([records, records.assign(location_id="tnx-0")]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Duplicate gauge"):
        load_study(case)


def test_peak_timing_volume_bias_and_incomplete_gauges():
    from neuralngen.distributed.training import gauge_metrics

    times = pd.date_range("2020-12-31 23:00", periods=4, freq="h")
    frame = pd.DataFrame(
        {
            "location_id": "nex-1",
            "time": times,
            "observed_m3s": [0.0, 3.0, 1.0, 0.0],
            "predicted_m3s": [0.0, 1.0, 4.0, 0.0],
        }
    )
    metrics = gauge_metrics(frame).iloc[0]
    assert metrics.volume_bias_pct == pytest.approx(25)
    assert metrics.rmse_m3s == pytest.approx((13 / 4) ** 0.5)
    assert metrics.peak_lag_h == 1
    assert metrics.peak_bias_m3s == 1
    frame.loc[0, "observed_m3s"] = np.nan
    frame.loc[0, "predicted_m3s"] = 1000.0
    partial = gauge_metrics(frame).iloc[0]
    assert partial.volume_bias_pct == pytest.approx(25)
    assert partial.peak_bias_m3s == 1
    assert np.isnan(partial.peak_lag_h)
    frame["observed_m3s"] = 0.0
    constant = gauge_metrics(frame).iloc[0]
    assert constant.status == "constant"
    assert np.isnan(constant.peak_lag_h)
    assert np.isnan(constant.volume_bias_pct)
    frame["observed_m3s"] = np.nan
    missing = gauge_metrics(frame).iloc[0]
    assert missing.status == "missing"
    assert missing.valid == 0
    assert np.isnan(missing.nse)
    frame.loc[0, "predicted_m3s"] = np.nan
    with pytest.raises(FloatingPointError):
        gauge_metrics(frame)


def test_reversing_volume_and_missing_clock_hours_have_undefined_diagnostics():
    from neuralngen.distributed.training import gauge_metrics

    frame = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", periods=3, freq="2h"),
            "location_id": "nex-1",
            "observed_m3s": [0.1, 0.2, -0.3],
            "predicted_m3s": [0.0, 1.0, 2.0],
        }
    )
    result = gauge_metrics(frame).iloc[0]
    assert result.status == "ok" and np.isfinite(result.nse)
    assert np.isnan(result.volume_bias_pct)
    assert np.isnan(result.peak_lag_h)
    frame["observed_m3s"] = [0.2, 0.2, -0.3]
    assert gauge_metrics(frame).volume_bias_pct.item() == pytest.approx(2900)


def test_cli_training_prediction_and_native_replay(case, tmp_path):
    from neuralngen.distributed.__main__ import main
    from neuralngen.distributed.bmi import (
        DEPTH,
        DISCHARGE,
        PRECIPITATION,
        TEMPERATURE,
        CatchmentBMI,
    )

    def cli(command, *args):
        main([command, str(case), *map(str, args)])

    run = tmp_path / "training"
    cli("train", run, "--epochs", 1)
    cli("train", run, "--epochs", 1, "--resume")
    model = run / json.loads((run / "best.json").read_text())["config"]
    cli("test", model, tmp_path / "test")
    deployment = tmp_path / "native"
    cli("realization", model, deployment)
    assert (deployment / "divides.txt").read_text().strip() == "cat-1,cat-2,cat-3"
    assert (deployment / "nexuses.txt").read_text().strip() == "nex-3,tnx-0"
    direct = tmp_path / "direct"
    cli("predict", model, direct)
    test = pd.read_csv(tmp_path / "test" / "predictions.csv")
    assert len(test) == 4
    outlet = pd.read_csv(direct / "outlet.csv")
    np.testing.assert_allclose(
        test.predicted_m3s, outlet.outlet_m3s.iloc[-4:], atol=1e-7, rtol=1e-6
    )
    # Drive the generated per-divide BMI files as independent hosts.
    for name in ["cat-1", "cat-2", "cat-3"]:
        driver = CatchmentBMI()
        driver.initialize(str(deployment / "bmi" / f"{name}.json"))
        wx = pd.read_csv(deployment / "forcing" / f"{name}.csv")
        q = []
        for step, (stamp, precip, temp) in enumerate(
            wx.itertuples(index=False, name=None)
        ):
            driver.set_value(PRECIPITATION, np.array([precip]))
            driver.set_value(TEMPERATURE, np.array([temp]))
            driver.update()
            q.append(
                [
                    step,
                    stamp,
                    driver.get_value_ptr(DEPTH)[0],
                    driver.get_value_ptr(DISCHARGE)[0],
                ]
            )
        driver.finalize()
        frame = pd.DataFrame(q, columns=["Time Step", "Time", DEPTH, DISCHARGE])
        frame.to_csv(deployment / "outputs" / f"{name}.csv", index=False)
    # Routing only uses the original clock and channel geometry.
    cfg = json.loads(case.read_text())
    cfg.update({"observations": "absent.csv", "attributes": "absent.csv"})
    case.write_text(json.dumps(cfg))
    replay = tmp_path / "replay"
    cli("route", deployment / "outputs", replay)
    assert (replay / "channel.bin").stat().st_size > 0
    routed = pd.read_csv(replay / "outlet.csv")
    assert routed.balance_error_m3.abs().max() < 1e-7
    np.testing.assert_allclose(
        routed.outlet_m3s, outlet.outlet_m3s, atol=1e-6, rtol=1e-5
    )
    np.testing.assert_allclose(
        routed.total_lateral_m3s, outlet.total_lateral_m3s, atol=1e-6, rtol=1e-5
    )
    frame.iloc[:-1].to_csv(deployment / "outputs" / "cat-3.csv", index=False)
    bad = tmp_path / "incomplete"
    with pytest.raises(ValueError, match="misaligned"):
        cli("route", deployment / "outputs", bad)
    assert not (bad / "predictions.csv").exists()
    assert not (bad / "outlet.csv").exists()
    assert not (bad / "channel.bin").exists()


def test_host_default_double_does_not_change_deployment_precision(case, tmp_path):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        study = load_study(case)
        model = study.new_model()
        assert model.input_mean.dtype == torch.double
        assert all(t.dtype == torch.float for t in model.network.parameters())
        run = tmp_path / "double"
        cfg = train(study, run, epochs=1)
        assert train(study, run, epochs=1, resume=True) == cfg
        assert torch.get_default_dtype() == torch.double
    finally:
        torch.set_default_dtype(previous)


def test_cannot_move_test_back_into_fitted_period(case, tmp_path):
    from neuralngen.distributed.__main__ import main
    from neuralngen.distributed.training import check_test_period

    original = load_study(case)
    config = train(original, tmp_path / "run", epochs=1)
    assert check_test_period(original, config)
    third_party = original.new_model().export_owp(tmp_path / "external")
    assert not check_test_period(original, third_party)
    data = json.loads(case.read_text())
    data["validation_start"] = str(original.domain.times[5])
    data["test_start"] = str(original.domain.times[6])
    case.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="overlaps training or validation"):
        main(["test", str(case), str(config), str(tmp_path / "invalid-test")])
    assert not (tmp_path / "invalid-test").exists()
    changed = load_study(case)
    record = config.parent / "selection.json"
    selection = json.loads(record.read_text())
    # The same cutoff must protect Python callers and previous local runs
    # created before the selection digest was recorded.
    for legacy in (False, True):
        if legacy:
            selection.pop("selection_sha256")
            record.write_text(json.dumps(selection))
        system = DistributedLSTM(OWPLSTM.from_owp(config), changed.domain)
        with pytest.raises(ValueError, match="overlaps training or validation"):
            evaluate(system, changed, period="test")


def test_selected_bundle_can_move_but_cannot_mix_records_or_scalers(case, tmp_path):
    from ruamel.yaml import YAML

    config = train(load_study(case), tmp_path / "run", epochs=1)
    model = OWPLSTM.from_owp(config)
    moved = config.parent.rename(tmp_path / "relocated") / config.name
    assert OWPLSTM.from_owp(moved).digest() == model.digest()
    record = moved.parent / "selection.json"
    original = record.read_text()
    metadata = json.loads(original)
    metadata["earliest_test_utc"] = "2000-01-01T00:00:00Z"
    record.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="disagrees"):
        OWPLSTM.from_owp(moved)
    record.write_text(original)
    path = moved.parent / "train_data/train_data_scaler.yml"
    yaml = YAML(typ="safe")
    scaler = yaml.load(path)
    scaler["attribute_means"]["elev_mean"] += 100
    yaml.dump(scaler, path)
    with pytest.raises(ValueError, match="disagrees"):
        OWPLSTM.from_owp(moved)


@pytest.mark.parametrize("label", [float("nan"), 0.1])
def test_training_requires_validation_variation_before_creating_run(
    case, tmp_path, label
):
    study = load_study(case)
    study.observed[:, study.validation] = label
    run = tmp_path / "invalid"
    with pytest.raises(ValueError, match="variable validation"):
        train(study, run)
    assert not run.exists()


def test_constant_features_are_neutral_when_transferring_a_bundle(case, tmp_path):
    study = load_study(case)
    study.domain.attributes[:, 0] = 300.0
    study.domain.attributes[:, 1] = 0.1
    study.domain.forcing[:, :, 1] = 278.75
    config = train(study, tmp_path / "uniform", epochs=1)
    selected = OWPLSTM.from_owp(config)
    assert selected.input_std[1:].tolist() == [1.0, 1.0, 1.0]
    assert not selected.network.lstm.weight_ih_l0[:, 1:].count_nonzero()
    weather = study.domain.forcing[:1].repeat(3, 1, 1)
    weather[1:, :, 1] += 3
    attrs = torch.tensor(
        [[300.0, 0.1], [700.0, 30.0], [100.0, 50.0]], dtype=torch.double
    )
    runoff, _ = selected(weather, attrs)
    for row in runoff[1:]:
        torch.testing.assert_close(row, runoff[0], atol=1e-6, rtol=1e-6)


def test_spatial_transfer_scores_unseen_gauge_without_training_labels(case, tmp_path):
    from neuralngen.distributed.__main__ import main

    model = train(load_study(case), tmp_path / "source", epochs=1)
    path = case.parent / "gauge.csv"
    rows = pd.read_csv(path)
    # A new reach has test observations only. Its data must never influence
    # the installed model's moments or impose a need for fitting labels.
    rows.iloc[-4:].assign(location_id="wb-1").to_csv(path, index=False)
    output = tmp_path / "holdout"
    main(["test", str(case), str(model), str(output)])
    metrics = pd.read_csv(output / "metrics.csv")
    assert metrics.location_id.tolist() == ["wb-1"]
    assert metrics.valid.tolist() == [4]
    study = load_study(case)
    with pytest.raises(ValueError, match="varying training observations at wb-1"):
        study.new_model()
    with pytest.raises(ValueError, match="varying training observations at wb-1"):
        study.gauge_scales()


def test_divide_diagnostics_use_the_split_and_local_area_even_at_missing_hours(case):
    study = load_study(case)
    study.observed[:, study.test.start] = float("nan")
    study.domain.forcing[0, study.test, 0] = 0.0
    system = DistributedLSTM(study.new_model(), study.domain)
    result = evaluate(system, study, "test")
    detail = result.divides
    assert result.metrics.valid.tolist() == [3]
    assert detail.hours.tolist() == [4, 4, 4]
    assert detail.divide_id.tolist() == ["cat-1", "cat-2", "cat-3"]
    assert detail.first_downstream_gauge.tolist() == ["wb-3"] * 3
    expected = study.domain.forcing[:, study.test, 0].sum(1)
    np.testing.assert_allclose(detail.precipitation_mm, expected)
    assert np.isnan(detail.runoff_ratio.iloc[0])
    np.testing.assert_allclose(
        detail.runoff_ratio.iloc[1:],
        detail.local_runoff_mm.iloc[1:] / detail.precipitation_mm.iloc[1:],
    )
    with torch.no_grad():
        direct = system(study.domain.forcing)
        depths = direct.local_mm_h[:, study.test].double().sum(1)
    np.testing.assert_allclose(detail.local_runoff_mm, depths, rtol=1e-6)
    np.testing.assert_allclose(
        detail.local_runoff_m3,
        depths.numpy() * np.array([10, 20, 15]) * 1000,
        rtol=1e-6,
    )


def test_almost_flat_outlet_warns_instead_of_silently_stagnating(case):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(case.parent / "fabric.gpkg")) as db, db:
        db.execute(
            'UPDATE "flowpath-attributes" SET So=4.754e-42 WHERE id=?', ("wb-3",)
        )
    with pytest.warns(UserWarning, match="Almost flat terminal wb-3"):
        assert load_domain(case).network.slope[-1] > 0


def test_terrain_extrapolation_is_reported_without_changing_the_input(
    case, tmp_path, capsys
):
    from neuralngen.distributed.__main__ import _check_attributes

    study = load_study(case)
    model = train(study, tmp_path / "run", epochs=1)
    capsys.readouterr()
    _check_attributes(study.domain, model)
    assert not capsys.readouterr().err
    study.domain.attributes[0, 0] = 9999
    _check_attributes(study.domain, model)
    report = capsys.readouterr().err
    assert "elev_mean outside training range" in report
    assert "1/3 divides including cat-1" in report
    assert "slope_mean" not in report
    assert study.domain.attributes[0, 0].item() == 9999
    table = pd.read_csv(model.parent / "validation_divides.csv")
    assert table.elev_mean.tolist() == [510, 320, 215]


@pytest.mark.parametrize(
    "locations, expected",
    [
        (["wb-3"], ("wb-3", "wb-3", "wb-3")),
        (["nex-3"], ("nex-3", "nex-3", None)),
        (["wb-3", "nex-3", "wb-1"], ("wb-1", "nex-3", "wb-3")),
        (["wb-1", "wb-3"], ("wb-1", "wb-3", "wb-3")),
    ],
)
def test_local_divides_are_assigned_to_first_observation(case, locations, expected):
    path = case.parent / "gauge.csv"
    observations = pd.read_csv(path)
    pd.concat([observations.assign(location_id=g) for g in locations]).to_csv(
        path, index=False
    )
    study = load_study(case)
    assert study.first_downstream_gauges() == expected


@pytest.mark.parametrize("location", ["wb-1", "nex-3"])
def test_reversals_require_verified_signed_observations(case, tmp_path, location):
    path = case.parent / "gauge.csv"
    frame = pd.read_csv(path).assign(location_id=location)
    frame.loc[[2, 10, 14], "discharge_m3s"] = -0.04
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Invalid discharge"):
        load_study(case)
    frame["signed_discharge_m3s"] = frame["discharge_m3s"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly one"):
        load_study(case)
    frame.drop(columns="discharge_m3s").to_csv(path, index=False)
    study = load_study(case)
    for window in (study.train, study.validation, study.test):
        assert np.nanmin(study.observed[0, window].numpy()) == pytest.approx(-0.04)
    config = train(study, tmp_path / "signed", epochs=1)
    restored = DistributedLSTM(OWPLSTM.from_owp(config), study.domain)
    result = evaluate(restored, study, "test")
    assert result.metrics.valid.item() == 4
    assert result.series.observed_m3s.min() == pytest.approx(-0.04)
    assert (result.divides.local_runoff_mm >= 0).all()


def test_signed_negative_outfall_requires_downstream_boundary(case):
    path = case.parent / "gauge.csv"
    frame = pd.read_csv(path).rename(columns={"discharge_m3s": "signed_discharge_m3s"})
    frame.loc[2, "signed_discharge_m3s"] = -0.04
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Reverse flow at free outfall"):
        load_study(case)


@pytest.mark.parametrize("filename", ["forcing.csv", "gauge.csv"])
@pytest.mark.parametrize("malformed", ["wide", "short"])
def test_malformed_csv_width_cannot_shift_values(case, filename, malformed):
    path = case.parent / filename
    lines = path.read_text().splitlines()
    if malformed == "wide":
        # With a usecols projection, the extra field silently becomes
        # rainfall or discharge. The real final column is dropped.
        for i in range(1, len(lines)):
            fields = lines[i].split(",")
            fields.insert(2, "7.5")
            lines[i] = ",".join(fields)
    else:
        lines[6] = lines[6].rsplit(",", 1)[0]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Malformed CSV row"):
        load_study(case)


def test_strict_csv_projection_preserves_metadata_and_blank_flows(case):
    path = case.parent / "gauge.csv"
    frame = pd.read_csv(path)
    frame.loc[1, "discharge_m3s"] = np.nan
    frame["note"] = "quality, checked\nwith two lines"
    frame.to_csv(path, index=False)
    study = load_study(case)
    assert study.observed[0, 1].isnan()
    assert study.observed[0, 2].item() == pytest.approx(1.8)


@pytest.mark.parametrize("field", ["forcings", "observations"])
def test_compressed_csv_preserves_width_and_rejects_embedded_nul(case, field):
    import gzip

    before = load_study(case)
    cfg = json.loads(case.read_text())
    original = case.parent / cfg[field]
    compressed = original.with_suffix(".csv.gz")
    cfg[field] = compressed.name
    case.write_text(json.dumps(cfg))
    compressed.write_bytes(gzip.compress(original.read_bytes()))
    after = load_study(case)
    torch.testing.assert_close(before.domain.forcing, after.domain.forcing)
    torch.testing.assert_close(before.observed, after.observed, equal_nan=True)
    lines = original.read_text().splitlines()
    for invalid, message in [(",extra", "Malformed CSV"), ("\x00.5", "NUL")]:
        changed = lines.copy()
        changed[1] += invalid
        compressed.write_bytes(gzip.compress("\n".join(changed).encode()))
        with pytest.raises(ValueError, match=message):
            load_study(case)
