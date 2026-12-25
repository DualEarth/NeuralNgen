"""One shared OWP model trained across independent drainage networks."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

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


@pytest.fixture
def cases(tmp_path):
    """Two disjoint basins in one fabric, with different climates and gauge counts."""
    fabric = write_example_gpkg(tmp_path / "fabric.gpkg")
    with closing(sqlite3.connect(fabric)) as db, db:
        db.executescript("""
            INSERT INTO divides VALUES ('cat-4','tnx-4',8);
            INSERT INTO flowpaths VALUES ('wb-4','tnx-4','cat-4');
            INSERT INTO nexus VALUES ('tnx-4','wb-0');
            INSERT INTO "flowpath-attributes" VALUES ('wb-4',2000,4,0.003,0.04,NULL);
            INSERT INTO "divide-attributes" VALUES ('cat-4',1200,50);
        """)
    dates = pd.date_range("2020-02-29 20:00", periods=16, freq="h")
    t = np.arange(len(dates))
    flows = {
        "wb-3": 2 + 0.5 * t,
        "nex-3": 0.3 + 0.2 * t,
        "wb-4": 0.8 + 0.02 * t,
    }
    # Unequal observation counts also distinguish pooled and per-basin moments.
    flows["nex-3"][5] = np.nan
    flows["wb-4"][[2, 3, 11]] = np.nan

    def write(outlet, sites, gauges):
        rain = pd.concat(
            [
                pd.DataFrame(
                    {
                        "time": dates,
                        "divide_id": f"cat-{site}",
                        "APCP_surface": site**2 * 0.1 + (t % 4),
                        "TMP_2maboveground": 295 - site**2 + 0.1 * t,
                    }
                )
                for site in sites
            ]
        )
        obs = pd.concat(
            [
                pd.DataFrame(
                    {"time": dates, "location_id": g, "discharge_m3s": flows[g]}
                )
                for g in gauges
            ]
        )
        forcing = f"{outlet}-forcing.csv"
        observations = f"{outlet}-gauges.csv"
        rain.to_csv(tmp_path / forcing, index=False)
        obs.to_csv(tmp_path / observations, index=False)
        case = tmp_path / f"{outlet}.json"
        case.write_text(
            json.dumps(
                {
                    "fabric": fabric.name,
                    "outlet": outlet,
                    "forcings": forcing,
                    "observations": observations,
                    "train_start": str(dates[2]),
                    "validation_start": str(dates[10]),
                    "test_start": str(dates[14]),
                }
            )
        )
        return case

    return write("wb-3", [3, 1, 2], ["nex-3", "wb-3"]), write("wb-4", [4], ["wb-4"])


@pytest.fixture
def studies(cases):
    return [load_study(path) for path in cases]


def _latest(run):
    return torch.load(run / "latest.pt", map_location="cpu", weights_only=True)


def test_shared_bundle_pools_training_samples_and_replays_each_basin(
    cases, studies, tmp_path
):
    run = tmp_path / "run"
    main(["train", *map(str, cases), str(run), "--epochs", "1"])
    best = json.loads((run / "best.json").read_text())
    config = run / best["config"]
    model = OWPLSTM.from_owp(config)

    # Independent oracle. A confluence sees 30 km² before the 15 km² downstream divide.
    areas = {"nex-3": 30, "wb-3": 45, "wb-4": 8}
    x = np.concatenate([s.domain.forcing[:, s.train].numpy() for s in studies])
    attrs = np.concatenate([s.domain.attributes.numpy() for s in studies])
    y = np.concatenate(
        [
            s.observed[i, s.train].numpy() * 3.6 / areas[g.location_id]
            for s in studies
            for i, g in enumerate(s.gauges)
        ]
    )
    np.testing.assert_allclose(
        model.input_mean, np.r_[x.mean((0, 1)), attrs.mean(0)], rtol=1e-12
    )
    np.testing.assert_allclose(
        model.input_std, np.r_[x.std((0, 1)), attrs.std(0)], rtol=1e-12
    )
    assert model.output_mean.item() == pytest.approx(np.nanmean(y), rel=1e-12)
    assert model.output_std.item() == pytest.approx(np.nanstd(y), rel=1e-12)

    folder = config.parent
    metrics = pd.read_csv(folder / "validation_metrics.csv").set_index("location_id")
    series = pd.read_csv(folder / "validation_predictions.csv", parse_dates=["time"])
    divides = pd.read_csv(folder / "validation_divides.csv").set_index("divide_id")
    assert sorted(metrics.index) == sorted(areas)
    assert sorted(divides.index) == ["cat-1", "cat-2", "cat-3", "cat-4"]
    assert len(series) == 12
    assert metrics.loc["wb-4", "valid"] == 3
    for study in studies:
        # Fresh independent states with the same exported parameters.
        result = evaluate(DistributedLSTM(model, study.domain), study)
        for row in result.metrics.itertuples():
            assert metrics.loc[row.location_id, "nse"] == pytest.approx(row.nse)
        for gauge, expected in result.series.groupby("location_id"):
            actual = series[series.location_id == gauge].sort_values("time")
            assert actual.time.tolist() == expected.time.tolist()
            np.testing.assert_allclose(
                actual.predicted_m3s, expected.predicted_m3s, atol=1e-8
            )
        for row in result.divides.itertuples():
            assert divides.loc[row.divide_id, "local_runoff_m3"] == pytest.approx(
                row.local_runoff_m3
            )

    # Independent validation objective using the training scales and the
    # number of available validation hours at each gauge.
    for study in studies:
        for i, gauge in enumerate(study.gauges):
            rows = series[series.location_id == gauge.location_id]
            err = rows.predicted_m3s - rows.observed_m3s
            scale = np.nanstd(study.observed[i, study.train].numpy())
            scale += 0.1 * np.nanstd(y) * areas[gauge.location_id] / 3.6
            assert metrics.loc[gauge.location_id, "normalized_mse"] == pytest.approx(
                np.nanmean((err / scale) ** 2)
            )
    assert best["validation_loss"] == pytest.approx(metrics.normalized_mse.mean())
    assert best["median_nse"] == pytest.approx(metrics.nse.median())
    history = pd.read_csv(run / "history.csv")
    assert history.scored_gauges.tolist() == [3]
    assert history.updates.tolist() == [1]


def test_selection_penalizes_a_failed_gauge_even_when_the_median_improves(
    studies, tmp_path, monkeypatch
):
    # In epoch 2 both gauges in the first basin are perfect, but the
    # other basin fails. Test selection and recovery with known predictions.
    original = training.gauge_metrics
    offsets = iter([0.1, 0.1, 0.0, 50.0])

    def controlled_metrics(series):
        series["predicted_m3s"] = series.observed_m3s.fillna(0) + next(offsets)
        return original(series)

    monkeypatch.setattr(training, "gauge_metrics", controlled_metrics)
    run = tmp_path / "selection"
    first = train(studies, run, epochs=1)
    selected = train(studies, run, epochs=2, resume=True)
    assert selected == first
    stats = pd.read_csv(run / "history.csv").set_index("epoch")
    assert stats.median_nse.idxmax() == 2
    assert stats.validation_loss.idxmin() == 1
    best = json.loads((run / "best.json").read_text())
    assert best["epoch"] == 1
    assert best["median_nse"] == pytest.approx(stats.median_nse[1])
    assert best["validation_loss"] == pytest.approx(stats.validation_loss[1])
    model = OWPLSTM.from_owp(selected)
    checkpoint = _latest(run)
    torch.testing.assert_close(model.state_dict(), checkpoint["best_model"])
    assert not torch.equal(
        checkpoint["model"]["network.head.weight"], model.network.head.weight
    )


def test_constant_validation_flow_has_residual_but_no_nse(studies, tmp_path):
    study = studies[-1]
    study.observed[:, study.validation] = 5.0
    config = train(studies, tmp_path / "constant", epochs=1)
    metrics = pd.read_csv(config.parent / "validation_metrics.csv")
    row = metrics.loc[metrics.location_id == "wb-4"].iloc[0]
    counts = pd.read_csv(tmp_path / "constant" / "history.csv")
    assert counts.loss_gauges.item() == 3
    assert counts.scored_gauges.item() == 2
    assert row.status == "constant" and np.isnan(row.nse)
    assert row.normalized_mse > 0
    selected = json.loads((config.parent / "selection.json").read_text())
    assert selected["validation_loss"] == pytest.approx(metrics.normalized_mse.mean())


def test_every_epoch_keeps_gauge_diagnostics_on_resume(studies, tmp_path):
    run = tmp_path / "run"
    train(studies, run, epochs=1)
    file = run / "validation_history.csv"
    file.unlink()
    train(studies, run, epochs=2, resume=True)
    history = pd.read_csv(file)
    assert history.groupby("epoch").size().tolist() == [3, 3]
    assert set(history.location_id) == {"wb-3", "nex-3", "wb-4"}
    stats = pd.read_csv(run / "history.csv")
    np.testing.assert_allclose(history.groupby("epoch").nse.median(), stats.median_nse)
    assert stats.zero_runoff_validation_divides.between(0, 4).all()
    assert stats.zero_runoff_basin_windows.between(0, 2).all()


def test_both_basins_supply_gradients_to_the_shared_model(studies, tmp_path):
    def fitted_weights(run):
        config = train(studies, tmp_path / run, epochs=1)
        model = OWPLSTM.from_owp(config)
        return torch.nn.utils.parameters_to_vector(model.parameters()).detach()

    baseline = fitted_weights("baseline")
    for i, study in enumerate(studies):
        # Keep the same training moments and missing hours while changing the
        # association between local weather and discharge in just one basin.
        observations = study.observed[:, study.train]
        original = observations.clone()
        for gauge in observations:
            valid = gauge.isfinite()
            gauge[valid] = gauge[valid].flip(0)
        changed = fitted_weights(f"reversed-{i}")
        assert not torch.allclose(baseline, changed)
        observations.copy_(original)


def test_residual_only_loss_weights_gauges_equally_across_basin_sizes(
    studies, tmp_path, monkeypatch
):
    # A reversing gauge drives some local heads below zero. Even then,
    # only errors in routed discharge may enter the optimizer's objective.
    a = studies[0]
    junction = next(i for i, g in enumerate(a.gauges) if g.location_id == "nex-3")
    a.observed[junction, a.train] -= 12
    forward = DistributedLSTM.forward
    results = {}

    def capture(system, *args):
        out = forward(system, *args)
        if system.training:
            results[len(system.area)] = out.discharge_m3s.detach().numpy()
            if len(system.area) == 3:
                assert (out.local_mm_h == 0).any()
        return out

    monkeypatch.setattr(DistributedLSTM, "forward", capture)
    run = tmp_path / "weighted"
    train(studies, run, epochs=1)
    # One update. Rebuild the full loss from the gauge series in physical units.
    depths = np.concatenate([s.observed_depth()[:, s.train].numpy() for s in studies])
    floor = 0.1 * np.nanstd(depths)
    losses = []
    for s in studies:
        q = results[len(s.domain.network)]
        for i, gauge in enumerate(s.gauges):
            p = q[list(gauge.faces)].sum(axis=0)
            y = s.observed[i, s.train].numpy()
            scale = np.nanstd(y) + floor * gauge.area_km2 / 3.6
            losses.append(np.nanmean(((p - y) / scale) ** 2))
    actual = pd.read_csv(run / "history.csv").mean_loss.item()
    assert actual == pytest.approx(np.mean(losses), rel=1e-7)


def test_one_update_per_observed_window(studies, tmp_path, monkeypatch):
    # Both observed, neither, second only, first only. Keep the fixture short.
    monkeypatch.setattr(training, "CHUNK_HOURS", 2)
    monkeypatch.setattr(training.SaintVenant, "prepare_training", lambda self: False)
    a, b = studies
    a.observed[:, 4:8] = torch.nan
    b.observed[:, 2:4] = torch.tensor([0.6, 0.9])
    b.observed[:, 4:6] = torch.nan
    b.observed[:, 8:10] = torch.nan
    b.observed[:, b.validation] = torch.nan
    run = tmp_path / "sparse"
    config = train(studies, run, epochs=1)
    history = pd.read_csv(run / "history.csv")
    assert history.updates.tolist() == [3]
    assert history.scored_gauges.tolist() == [2]
    assert history.loss_gauges.tolist() == [2]
    # Count actual Adam updates as well as the training log.
    moments = _latest(run)["optimizer"]["state"]
    assert {int(row["step"]) for row in moments.values()} == {3}
    metrics = pd.read_csv(config.parent / "validation_metrics.csv").set_index(
        "location_id"
    )
    assert metrics.loc["wb-4", "status"] == "missing"
    assert np.isnan(metrics.loc["wb-4", "normalized_mse"])
    assert history.validation_loss.item() == pytest.approx(
        metrics.loc[["nex-3", "wb-3"], "normalized_mse"].mean()
    )


def test_restart_tracks_second_region_but_excludes_future_test_data(studies, tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    original = train(studies, full, epochs=2)
    b = studies[1]
    b.observed[:, b.test] += 100
    b.domain.forcing[:, b.test] += 25
    train(studies, split, epochs=1)
    # A CSV and a NetCDF can represent the same hourly UTC instants with
    # different timestamp resolution. Older pandas normalizes both to ns.
    seconds = pd.DatetimeIndex(b.domain.times.to_numpy(dtype="datetime64[s]"))
    studies[1] = replace(b, domain=replace(b.domain, times=seconds))
    resumed = train(studies, split, epochs=2, resume=True)
    reference, actual = _latest(full), _latest(split)
    torch.testing.assert_close(reference["model"], actual["model"], rtol=0, atol=0)
    torch.testing.assert_close(
        reference["optimizer"], actual["optimizer"], rtol=0, atol=0
    )
    assert torch.equal(reference["rng"], actual["rng"])
    assert original.parent.name == resumed.parent.name
    predictions = "validation_predictions.csv"
    assert (original.parent / predictions).read_bytes() == (
        resumed.parent / predictions
    ).read_bytes()
    b.domain.forcing[0, b.train.start, 0] += 0.5
    with pytest.raises(ValueError):
        train(studies, split, epochs=2, resume=True)


@pytest.mark.parametrize(
    "problem",
    ["empty", "clock", "split", "divide_ids", "reach_ids", "nexus_ids", "gauge"],
)
def test_invalid_regional_inputs_fail_before_fitting(studies, tmp_path, problem):
    a, b = studies
    if problem == "clock":
        b = replace(
            b, domain=replace(b.domain, times=b.domain.times + pd.Timedelta(hours=1))
        )
    elif problem == "split":
        b = replace(b, train=slice(2, 9), validation=slice(9, 14))
    elif problem == "gauge":
        b = replace(
            b, gauges=(replace(b.gauges[0], location_id=a.gauges[0].location_id),)
        )
    elif problem != "empty":
        duplicate = getattr(a.domain.network, problem)[0]
        net = replace(b.domain.network, **{problem: (duplicate,)})
        b = replace(b, domain=replace(b.domain, network=net))

    run = tmp_path / "invalid"
    with pytest.raises(ValueError):
        train([] if problem == "empty" else [a, b], run, epochs=1)
    assert not run.exists()


def test_regional_gradient_through_lstm_and_routing_matches_finite_difference(studies):
    # Hold the warm start fixed as in one detached training window. Disabling
    # dropout keeps both sides of the finite difference on the same function.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(training.SEED)
        region = training._Region(studies)
    starts = [
        training._prime(system, s.domain, s.train.start)
        for system, s in zip(region.systems, studies)
    ]
    for system in region.systems:
        system.train()  # Include hydraulic recomputation on the backward pass.
    region.local.eval()

    def objective():
        terms = []
        for system, s, state in zip(region.systems, studies, starts):
            out = system(s.domain.forcing[:, s.train], state)
            predicted = s.gauge_discharge(out.discharge_m3s)
            observed = s.observed[:, s.train]
            scales = s.gauge_scales(region.local.output_std)
            for p, y, scale in zip(predicted, observed, scales):
                valid = torch.isfinite(y)
                terms.append(((p[valid] - y[valid]) / scale).square().mean())
        return torch.stack(terms).mean()

    objective().backward()
    # Check the recurrent layer and the head separately so a large output
    # gradient cannot hide a disconnected path through the LSTM.
    network = region.local.network
    with torch.no_grad():
        for layer in (network.lstm, network.head):
            parameters = list(layer.parameters())
            gradients = [p.grad for p in parameters]
            norm = torch.nn.utils.parameters_to_vector(gradients).norm()
            assert torch.isfinite(norm) and norm > 0
            original = [p.clone() for p in parameters]
            epsilon = 1e-3
            values = []
            for step in (epsilon, -epsilon):
                for p, value, grad in zip(parameters, original, gradients):
                    p.copy_(value + step * (grad / norm))
                values.append(objective().item())
            for p, value in zip(parameters, original):
                p.copy_(value)
            slope = (values[0] - values[1]) / (2 * epsilon)
            assert slope == pytest.approx(norm.item(), rel=2e-3)


def test_broadcast_moments_weight_all_divides_without_reducing_repeated_data(
    studies, monkeypatch
):
    from neuralngen.distributed.data import _weather_moments

    big, small = studies
    copies = big.domain.forcing[:1].expand_as(big.domain.forcing)
    shared = replace(big, domain=replace(big.domain, forcing=copies))
    x = torch.cat([copies[:, big.train], small.domain.forcing[:, small.train]])
    expected = torch.std_mean(x, dim=(0, 1), unbiased=False)
    original = torch.std_mean

    def check_size(weather, **kwargs):
        assert weather.size(0) == 1
        return original(weather, **kwargs)

    monkeypatch.setattr(torch, "std_mean", check_size)
    torch.testing.assert_close(_weather_moments([shared, small]), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA routing")
def test_gpu_regional_batch_matches_independent_solves(studies, tmp_path, monkeypatch):
    pytest.importorskip("cuda.bindings")
    # Two groups of unequal size, sparse observations and a partially unscored window.
    monkeypatch.setattr(training, "CHUNK_HOURS", 4)
    studies[1].observed[:, 6:10] = torch.nan
    studies[1].observed[:, 2:6] = torch.tensor([0.5, 0.4, 0.6, 0.9])
    together = tmp_path / "together"
    train(studies, together, epochs=2, device="cuda")
    split = tmp_path / "resumed"
    train(studies, split, epochs=1, device="cuda")
    best = train(studies, split, epochs=2, device="cuda", resume=True)
    reference = _latest(together)
    assert reference["cudnn_rnn_precision"] == "ieee"
    assert reference["routing_device"] == reference["device"]
    resumed = _latest(split)
    for key in ("model", "optimizer", "cuda_rng"):
        torch.testing.assert_close(reference[key], resumed[key], rtol=0, atol=0)
    pd.testing.assert_frame_equal(
        pd.DataFrame(reference["validation_history"]),
        pd.DataFrame(resumed["validation_history"]),
    )
    # The selected export must independently reproduce CPU evaluation.
    model = OWPLSTM.from_owp(best)
    expected = pd.read_csv(best.parent / "validation_predictions.csv")
    for study in studies:
        actual = evaluate(DistributedLSTM(model, study.domain), study).series
        rows = expected[expected.location_id.isin(actual.location_id)]
        np.testing.assert_allclose(
            actual.predicted_m3s, rows.predicted_m3s, atol=1e-11, rtol=1e-10
        )
    with monkeypatch.context() as m:
        m.setattr(
            training,
            "_groups",
            lambda systems: [slice(i, i + 1) for i in range(len(systems))],
        )
        solo = tmp_path / "solo"
        train(studies, solo, epochs=2, device="cuda")
    separate = _latest(solo)
    torch.testing.assert_close(
        reference["model"], separate["model"], rtol=1e-6, atol=1e-7
    )
    assert reference["best_loss"] == pytest.approx(separate["best_loss"], rel=1e-6)


def test_signature_of_shared_weather_matches_materialized_copies(studies):
    study = studies[0]
    forcing = study.domain.forcing
    broadcast = forcing[:1].expand_as(forcing)
    dense = broadcast.contiguous()

    def signature(values):
        domain = replace(study.domain, forcing=values)
        return training._fingerprint(replace(study, domain=domain))

    assert signature(broadcast) == signature(dense)
    dense[1, study.test.start, 0] += 1
    assert signature(broadcast) == signature(dense)
    dense[1, study.validation.start, 0] += 1
    assert signature(broadcast) != signature(dense)


@pytest.mark.parametrize("modern", [True, False])
def test_recurrent_precision_is_scoped_and_preserves_legacy_restarts(
    monkeypatch, modern
):
    from types import SimpleNamespace

    backend = SimpleNamespace(allow_tf32=True)
    if modern:
        backend.rnn = SimpleNamespace(fp32_precision="tf32")
    monkeypatch.setattr(training.torch.backends, "cudnn", backend)

    def enabled():
        return backend.rnn.fp32_precision == "tf32" if modern else backend.allow_tf32

    with training._recurrent_precision({}):
        assert enabled()
    strict = training._recurrent_precision({"cudnn_rnn_precision": "ieee"})
    with pytest.raises(RuntimeError, match="interrupted"), strict:
        assert not enabled()
        raise RuntimeError("interrupted")
    assert enabled()
    invalid = training._recurrent_precision({"cudnn_rnn_precision": "typo"})
    with pytest.raises(ValueError, match="precision"), invalid:
        pytest.fail("Corrupt checkpoint executed")


def test_depth_transition_changes_training_only_and_survives_resume(
    cases, studies, tmp_path
):
    control = tmp_path / "gauge"
    direct = tmp_path / "depth"
    resumed = tmp_path / "resumed"
    train(studies, control, epochs=2)
    main(
        [
            "train",
            *map(str, cases),
            str(direct),
            "--epochs",
            "2",
            "--pooled-depth-after",
            "1",
        ]
    )
    train(studies, resumed, epochs=1, pooled_depth_after=1)
    with pytest.raises(ValueError, match="recipe"):
        train(studies, resumed, epochs=2, resume=True)
    with pytest.raises(ValueError, match="recipe"):
        train(studies, resumed, epochs=2, resume=True, pooled_depth_after=2)
    train(studies, resumed, epochs=2, resume=True, pooled_depth_after=1)
    first, second, repeated = map(_latest, (control, direct, resumed))
    assert first["fingerprint"] != second["fingerprint"]
    assert second["fingerprint"] == repeated["fingerprint"]
    assert second["history"][0]["mean_loss"] == first["history"][0]["mean_loss"]
    assert second["history"][1]["mean_loss"] != first["history"][1]["mean_loss"]
    assert [h["training_scale"] for h in second["history"]] == ["gauge", "pooled_depth"]
    torch.testing.assert_close(second["model"], repeated["model"], atol=0, rtol=0)
    torch.testing.assert_close(
        second["optimizer"], repeated["optimizer"], atol=0, rtol=0
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(second["validation_history"]),
        pd.DataFrame(repeated["validation_history"]),
        check_exact=True,
    )
    original = json.loads((control / "study.json").read_text())
    changed = json.loads((direct / "study.json").read_text())
    assert changed["pooled_depth_after"] == 1
    pooled_std = np.nanstd(
        np.concatenate([s.observed_depth()[:, s.train].numpy() for s in studies])
    )
    for base, updated in zip(original["basins"], changed["basins"]):
        assert base["gauge_scales_m3s"] == updated["gauge_scales_m3s"]
        for g, s, p in zip(
            updated["gauges"], updated["gauge_scales_m3s"], updated["pooled_scales_m3s"]
        ):
            assert p == pytest.approx(pooled_std * g["area_km2"] / 3.6)
            for row in second["validation_history"]:
                if row["location_id"] == g["location_id"]:
                    assert row["normalized_mse"] == pytest.approx(
                        (row["rmse_m3s"] / s) ** 2
                    )


@pytest.mark.parametrize("switch", [0, -1, True, 1.5])
def test_invalid_depth_transition(studies, tmp_path, switch):
    with pytest.raises(ValueError, match="positive epoch"):
        train(studies, tmp_path / "invalid", epochs=1, pooled_depth_after=switch)
    with pytest.raises(ValueError, match="multiple networks"):
        train(studies[0], tmp_path / "invalid", epochs=1, pooled_depth_after=1)
