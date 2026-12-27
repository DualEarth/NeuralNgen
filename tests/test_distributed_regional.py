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


def test_grouped_cpu_replay_keeps_order_and_training_gradients(studies, monkeypatch):
    from threading import get_ident

    from neuralngen.distributed.routing import Routed

    domains = [s.domain for s in studies]
    model = training.new_regional_model(tuple(studies))
    systems = [DistributedLSTM(model, d).eval() for d in domains]
    caller = get_ident()
    calls = []
    runoff = DistributedLSTM.runoff

    def record(self, *args):
        calls.append((get_ident(), torch.is_grad_enabled()))
        return runoff(self, *args)

    def route(channels, lateral, states):
        assert get_ident() == caller
        return [Routed(q, state, None, 0) for q, state in zip(lateral, states)]

    monkeypatch.setattr(DistributedLSTM, "runoff", record)
    monkeypatch.setattr(training, "route_cuda_group", route)

    rng = torch.get_rng_state()
    states = [None, None]
    for window in (slice(0, 4), slice(4, 8)):
        outputs = training._advance(systems, domains, states, window)
        with torch.no_grad():
            for s, d, state, out in zip(systems, domains, states, outputs):
                expected = runoff(s, d.forcing[:, window], state)
                actual = (out.local_mm_h, out.state.lstm, out.discharge_m3s)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        states = [o.state for o in outputs]
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(calls) == 4 and not any(grad for _, grad in calls)
    if hasattr(torch, "get_autocast_dtype"):
        assert all(thread != caller for thread, _ in calls)

    calls.clear()
    for system in systems:
        system.train()
    outputs = training._advance(systems, domains, states, slice(8, 10), [True, False])
    assert calls == [(caller, True), (caller, False)]
    assert [out.discharge_m3s.requires_grad for out in outputs] == [True, False]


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
            scale += 0.1 * areas[gauge.location_id] / 3.6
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
    floor = 0.1  # mm/h in physical depth units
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
            scales = s.gauge_scales()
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
            lambda systems, *, frozen=False: [
                slice(i, i + 1) for i in range(len(systems))
            ],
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


def test_frozen_training_scores_exclude_warm_up_and_keep_chunk_boundaries(
    studies, tmp_path, monkeypatch
):
    # Warm-up ends inside the first chunk, and the final fit chunk is partial.
    monkeypatch.setattr(training, "CHUNK_HOURS", 4)
    run = tmp_path / "replay"
    config = train(studies, run, epochs=1)
    model = OWPLSTM.from_owp(config)
    fit = pd.read_csv(run / "fitting_history.csv").set_index("location_id")
    assert len(fit) == 3
    inactive = all_zero = divide_hours = network_hours = 0
    for study in studies:
        system = DistributedLSTM(model, study.domain).eval()
        with torch.no_grad():
            out = system(study.domain.forcing[:, : study.train.stop])
        local = out.local_mm_h[:, study.train]
        inactive += int((local == 0).sum())
        all_zero += int((local == 0).all(dim=0).sum())
        divide_hours += local.numel()
        network_hours += local.shape[1]
        flows = study.gauge_discharge(out.discharge_m3s)[:, study.train].numpy()
        for i, gauge in enumerate(study.gauges):
            row = fit.loc[gauge.location_id]
            obs = study.observed[i, study.train].numpy()
            good = np.isfinite(obs)
            y = obs[good]
            p = flows[i, good]
            assert row.hours == len(obs) and row.valid == good.sum()
            assert row.nse == pytest.approx(
                1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2),
                rel=1e-5,
                abs=1e-6,
            )
            assert row.volume_bias_pct == pytest.approx(
                100 * (p.sum() / y.sum() - 1), rel=1e-5, abs=1e-5
            )
    history = pd.read_csv(run / "history.csv").iloc[0]
    assert history.frozen_train_median_nse == pytest.approx(fit.nse.median())
    assert history.frozen_train_loss == pytest.approx(fit.normalized_mse.mean())
    assert history.frozen_train_median_abs_bias_pct == pytest.approx(
        fit.volume_bias_pct.abs().median()
    )
    assert history.frozen_train_zero_divide_pct == pytest.approx(
        100 * inactive / divide_hours
    )
    assert history.frozen_train_zero_network_pct == pytest.approx(
        100 * all_zero / network_hours
    )
    assert history.validation_seconds > 0 and history.training_seconds > 0


def test_nonwinning_epoch_retains_reloadable_owp_weights(
    studies, tmp_path, monkeypatch
):
    # One epoch per process, forcing the first one to win.
    run = tmp_path / "archive"
    config = train(studies, run, epochs=1)
    old = OWPLSTM.from_owp(config)
    original = training.gauge_metrics

    def worse(series):
        result = original(series)
        result["rmse_m3s"] += 1.0e6
        return result

    monkeypatch.setattr(training, "gauge_metrics", worse)
    assert config == train(studies, run, epochs=2, resume=True)
    second = run / "epoch-002"
    candidate = OWPLSTM.from_owp(second / "config.yml")
    ck = _latest(run)
    torch.testing.assert_close(candidate.state_dict(), ck["model"], rtol=0, atol=0)
    assert old.digest() == OWPLSTM.from_owp(config).digest()
    assert candidate.digest() != old.digest()
    assert candidate.earliest_test_utc == old.earliest_test_utc
    saved = json.loads((second / "selection.json").read_text())
    assert saved["epoch"] == 2
    assert saved["validation_loss"] == ck["history"][-1]["validation_loss"]
    assert saved["fit_signature"] == ck["fingerprint"]
    assert not (second / "validation_predictions.csv").exists()
    # Recover the current epoch without another update.
    second.rename(tmp_path / "moved")
    (run / "fitting_history.csv").unlink()
    assert train(studies, run, epochs=2, resume=True) == config
    assert OWPLSTM.from_owp(second / "config.yml").digest() == candidate.digest()
    assert pd.read_csv(run / "fitting_history.csv").groupby(
        "epoch"
    ).size().tolist() == [3, 3]


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_fitting_replay_preserves_router_precision(studies, dtype):
    study = studies[1]
    observed = torch.arange(len(study.domain.times), dtype=dtype)[None, :]
    study = replace(study, observed=observed)
    pred = observed.double() + 1.0e-8
    replay = training.FittingReplay(study)
    output = training.Simulation(torch.zeros_like(pred), pred, None, None)
    replay.record(slice(0, pred.shape[1]), output)
    np.testing.assert_array_equal(replay.pred, pred[:, study.train])
    assert replay.metrics().rmse_m3s.item() == pytest.approx(1.0e-8, abs=1e-14)


def test_wrong_epoch_rejected_even_if_parameters_match(studies, tmp_path):
    from shutil import copytree

    run = tmp_path / "archive"
    train(studies, run, epochs=1)
    second = copytree(run / "epoch-001", run / "epoch-002")
    ck = _latest(run)
    region = training._Region(studies)
    with pytest.raises(ValueError, match="Saved epoch"):
        training._export_epoch(run, ck, region, 2, ck["model"])
    assert json.loads((second / "selection.json").read_text())["epoch"] == 1


def test_redirected_progress_includes_long_running_windows(monkeypatch, capsys):
    from types import SimpleNamespace

    clock = iter((0.0, 250.0, 310.0, 400.0, 630.0))
    monkeypatch.setattr(training, "time", SimpleNamespace(monotonic=clock.__next__))
    windows = [object() for _ in range(4)]
    assert list(training._progress(windows, "Training", "window")) == windows
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Training completed 2/4 windows in 5.2 min",
        "Training completed 4/4 windows in 10.5 min",
    ]


def test_physical_scale_is_invariant_to_other_networks_and_parent_moments(studies):
    first, second = studies
    wet = replace(second, observed=100 * second.observed)
    a = training._Region(studies)
    b = training._Region((first, wet))
    assert a.local.output_std != b.local.output_std
    assert torch.equal(a.scales[0], b.scales[0])
    for s, scales in zip(studies, a.scales):
        for g, y, scale in zip(s.gauges, s.observed[:, s.train], scales):
            assert scale.item() == pytest.approx(
                np.nanstd(y.numpy()) + 0.1 * g.area_km2 / 3.6
            )


def test_new_recipe_preserves_case_hashes_and_rejects_old_optimizer_history(
    studies, tmp_path, monkeypatch
):
    import hashlib

    run = tmp_path / "restart"
    region = training._Region(studies)
    train(studies, run, epochs=1)
    info = json.loads((run / "study.json").read_text())
    assert info["gauge_offset_mm_h"] == 0.1
    assert info["recipe_version"] == training.RECIPE_VERSION
    assert info["fingerprint"] == region.signature
    keys = [b["case_signature"] for b in info["basins"]]
    old = hashlib.sha256("".join(keys).encode()).hexdigest()
    assert old == region.input_signature != region.signature
    with monkeypatch.context() as m:
        m.setattr(training, "CHUNK_HOURS", 32)
        other = training._Region(studies)
        assert other.input_signature == old
        assert other.signature != region.signature
    ck = _latest(run)
    ck["fingerprint"] = old
    torch.save(ck, run / "latest.pt")
    with pytest.raises(ValueError, match="recipe"):
        train(studies, run, resume=True, epochs=2)
    assert _latest(run)["epoch"] == 1


def test_runoff_weights_respect_nested_gauges_and_disjoint_areas(studies):
    from neuralngen.distributed.optimization import upstream_weights

    a, b = studies
    areas = torch.tensor(a.domain.network.area_km2, dtype=torch.double)
    weights = upstream_weights(studies)
    assert weights.shape == (3, 4)
    for g, w in zip(a.gauges, weights):
        expected = areas.clone()
        if g.location_id == "nex-3":
            expected[2] = 0
        torch.testing.assert_close(w[:3], expected / expected.sum())
        assert w[3] == 0
    np.testing.assert_array_equal(weights[2], [0, 0, 0, 1])
    wrong = replace(b, gauges=(replace(b.gauges[0], area_km2=9),))
    with pytest.raises(ValueError, match="upstream areas"):
        upstream_weights([a, wrong])


def test_signed_initialization_updates_inactive_heads_and_excludes_future(studies):
    from copy import deepcopy

    from neuralngen.distributed.optimization import initialize_runoff

    for s in studies:
        s.observed[:, 4:6] = torch.nan
    template = training.new_regional_model(studies)
    with torch.no_grad():
        template.network.head.bias.fill_(-100.0)
    before = template.network.head.bias.item()
    windows = [slice(i, i + 2) for i in (2, 4, 6, 8)]

    def fit():
        model = deepcopy(template)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(101)
            record = initialize_runoff(model, studies, windows, 1)
        assert record[0]["updates"] == 3
        assert model.network.head.bias.item() > before
        return model

    first = fit()
    for s in studies:
        s.observed[:, s.validation.start :] += 10000.0
        s.domain.forcing[:, s.validation.start :] += 999.0
    second = fit()
    torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pretrained_restart_skips_initialization_and_replays_exactly(
    studies, tmp_path, monkeypatch, device
):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("Requires CUDA routing")
        pytest.importorskip("cuda.bindings")
    run = tmp_path / "resumed"
    reference = tmp_path / "direct"
    train(studies, reference, epochs=2, pretrain=True, device=device)

    def stop_before_routing(*args, **kwargs):
        raise InterruptedError("before first routed update")

    with monkeypatch.context() as m:
        m.setattr(training, "train_epoch", stop_before_routing)
        with pytest.raises(InterruptedError, match="before first routed"):
            train(studies, run, epochs=1, pretrain=True, device=device)
    initial = _latest(run)
    assert initial["epoch"] == 0 and initial["best_epoch"] is None
    assert initial["optimizer"]["state"] == {}
    assert initial["routing_device"] == initial["device"]
    metadata = json.loads((run / "study.json").read_text())
    assert len(metadata["initialization_history"]) == 9
    assert all(row["updates"] == 1 for row in metadata["initialization_history"])
    with pytest.raises(ValueError, match="recipe"):
        train(studies, run, epochs=2, resume=True)
    monkeypatch.setattr(
        training, "initialize_runoff", lambda *a: pytest.fail("Repeated initialization")
    )
    train(studies, run, epochs=1, pretrain=True, resume=True, device=device)
    train(studies, run, epochs=2, pretrain=True, resume=True, device=device)
    first, second = _latest(reference), _latest(run)
    assert first["fingerprint"] == second["fingerprint"]
    keys = ["model", "optimizer", "rng"]
    if device == "cuda":
        keys.append("cuda_rng")
    for key in keys:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    for key in ("validation_history", "fitting_history"):
        pd.testing.assert_frame_equal(
            pd.DataFrame(first[key]), pd.DataFrame(second[key]), check_exact=True
        )
    for row in first["history"]:
        assert row["learning_rate"] == pytest.approx(0.0001)
        assert row["updates"] == 1
    for options in ({"fine_tune": "parent"}, {"pooled_depth_after": 1}):
        with pytest.raises(ValueError, match="fresh fit"):
            targets = studies[:1] if "fine_tune" in options else studies
            train(targets, tmp_path / "bad", pretrain=True, **options)


@pytest.mark.parametrize("issue", ["absent", "foreign", "recipe"])
def test_resume_checks_study_before_publishing(studies, tmp_path, issue):
    run = tmp_path / "fit"
    train(studies, run, epochs=1)
    path = run / "study.json"
    meta = json.loads(path.read_text())
    if issue == "absent":
        path.rename(run / "relocated.json")
    else:
        if issue == "foreign":
            meta["fingerprint"] = "0" * 64
        else:
            meta["gauge_offset_mm_h"] = 2
        path.write_text(json.dumps(meta))
    tracked = [run / "latest.pt", run / "history.csv", run / "best.json"]
    original = [(p.stat().st_mtime_ns, p.read_bytes()) for p in tracked]
    with pytest.raises(ValueError, match="study.json"):
        train(studies, run, epochs=1, resume=True)
    assert original == [(p.stat().st_mtime_ns, p.read_bytes()) for p in tracked]
