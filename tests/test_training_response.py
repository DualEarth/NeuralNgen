"""Training-only runoff checks on a nested, partly observed network."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import Domain, Study, _gauges
from neuralngen.distributed.fabric import load_network, write_example_gpkg
from neuralngen.distributed.optimization import upstream_weights


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_training_response

    return verify_training_response


@pytest.fixture
def study(tmp_path):
    network = load_network(write_example_gpkg(tmp_path / "fabric.gpkg"))
    times = pd.date_range("2009-09-01", periods=100, freq="h")
    t = torch.arange(len(times), dtype=torch.double)
    weather = torch.stack((t % 3, 280 + t % 7), dim=1)
    static = torch.tensor([[200, 4], [300, 5], [400, 6]], dtype=torch.double)
    domain = Domain(network, times, weather.expand(3, -1, -1), static)
    gauges = _gauges(network, {"wb-3", "nex-3"}, None)
    y = torch.stack((t % 5, t % 8))
    y[1, 7:11] = torch.nan
    return Study(domain, gauges, y, slice(4, 80), slice(80, 95), slice(95, 100))


def test_panel_rejects_holdout_before_reading_weather(tmp_path, check):
    folder = tmp_path / "owp_snow"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"train": {}, "holdout": {check.MIXED[0]: "forbidden"}})
    )
    with pytest.raises(ValueError, match="spatial holdout"):
        check.panel(tmp_path, "mixed")


def test_reader_stays_inside_source_training(study, monkeypatch, check):
    monkeypatch.setattr(check, "HOURS", 24)
    monkeypatch.setattr(check, "SPIN", 4)
    t = study.domain.times
    result = check._shorten(study, t[6])
    assert result.domain.times[0] == t[2]
    assert result.domain.times[-1] < t[study.train.stop]
    assert result.observed[:, :4].isnan().all()
    assert result.observed[:, -1].isnan().all()
    torch.testing.assert_close(
        result.observed[:, result.train], study.observed[:, 6:30], equal_nan=True
    )
    assert study.observed[:, :4].isfinite().all()
    for start in (t[3], t[9]):
        with pytest.raises(ValueError, match="training data"):
            check._shorten(study, start)


def test_frozen_replay_uses_route_and_observation_mask(
    study, monkeypatch, tmp_path, check
):
    monkeypatch.setattr(tr, "CHUNK_HOURS", 7)
    ids = ["00000001", "00000002"]
    brief = replace(study, train=slice(4, 18), validation=slice(18, 95))
    region = tr._Region([brief])
    before = region.local.digest()
    path = tmp_path / "frozen.npz"
    scores = check.replay(region, ids, path)
    assert region.local.digest() == before
    assert region.local.training
    assert scores.gauge.tolist() == ids
    assert scores.valid.tolist() == [14, 10]
    with np.load(path) as data:
        q, y = data["q"], data["y"]
        np.testing.assert_array_equal(
            data["time"], brief.domain.times[brief.train].to_numpy()
        )
        np.testing.assert_allclose(y, brief.observed_depth()[:, brief.train].numpy())
        np.testing.assert_allclose(
            data["a"], upstream_weights([brief]).numpy() @ data["local"]
        )
        totals = pd.read_csv(tmp_path / "frozen_divides.csv")
        assert totals.divide_id.tolist() == data["divide"].tolist()
        np.testing.assert_allclose(totals.local_runoff_mm, data["local"].sum(axis=1))
        np.testing.assert_allclose(
            totals.zero_fraction, (data["local"] == 0).mean(axis=1)
        )
        assert not np.allclose(data["a"], q)
        for i in range(2):
            valid = np.isfinite(y[i])
            p, o = q[i, valid], y[i, valid]
            direct = data["a"][i, valid]
            assert scores.direct_nse[i] == pytest.approx(
                1 - ((direct - o) ** 2).mean() / o.var()
            )
            assert scores.direct_volume_bias_pct[i] == pytest.approx(
                100 * (direct - o).sum() / o.sum()
            )
            assert scores.nse[i] == pytest.approx(1 - ((p - o) ** 2).mean() / o.var())
            assert scores.volume_bias_pct[i] == pytest.approx(
                100 * (p - o).sum() / o.sum()
            )


def test_state_cache_is_chronological_and_tracks_weight_changes(
    study, check, monkeypatch
):
    import response_fit as fit

    monkeypatch.setattr(tr, "CHUNK_HOURS", 7)
    model = study.new_model()
    x = study.domain.forcing
    a = study.domain.attributes
    windows = tr._training_windows(study.train)
    snapshot = fit._initial_states(model, x, a, windows)
    for i, w in enumerate(windows):
        _, expected = model.signed_runoff(x[:, : w.start], a)
        torch.testing.assert_close(snapshot[i], expected)
        assert not any(v.requires_grad for v in snapshot[i])
    with torch.no_grad():
        model.network.lstm.weight_ih_l0.add_(0.01)
    changed = fit._initial_states(model, x, a, windows)
    assert not torch.equal(snapshot[-1][0], changed[-1][0])


def test_shuffled_updates_exclude_missing_windows_and_future_labels(
    study, check, monkeypatch
):
    import response_fit as fit

    monkeypatch.setattr(fit, "PASSES", 3)
    monkeypatch.setattr(tr, "CHUNK_HOURS", 4)
    study.observed[:, 8:12] = torch.nan

    def train(s):
        torch.manual_seed(101)
        model = s.new_model()
        before = model.digest()
        history = fit.warm_start(model, [s], 101)
        assert model.digest() != before
        assert [row["updates"] for row in history] == [18] * 3
        return model

    a = train(study)
    altered = replace(study, observed=study.observed.clone())
    altered.observed[:, study.train.stop :] = 123456.0
    b = train(altered)
    assert a.digest() == b.digest()
    shifted = replace(study, train=slice(5, 80))
    with pytest.raises(ValueError, match="offsets"):
        fit.warm_start(a, [study, shifted], 101)


def test_holdout_check_includes_coastal_plan(check, tmp_path, monkeypatch):
    snow = tmp_path / "owp_snow"
    snow.mkdir()
    (snow / "manifest.json").write_text(json.dumps({"train": {}, "holdout": {}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"holdouts": ["11143200"]}))
    monkeypatch.setattr(check, "COAST_PLAN", plan)
    with pytest.raises(ValueError, match="spatial holdout"):
        check.panel(tmp_path, "coast")


def test_different_years_match_by_calendar_and_keep_separate_histories(
    study, check, monkeypatch
):
    import response_fit as fit

    monkeypatch.setattr(fit, "PASSES", 1)
    monkeypatch.setattr(tr, "CHUNK_HOURS", 7)

    def shifted(offset):
        net = study.domain.network
        suffix = lambda keys: tuple(key + "0" for key in keys)
        other = replace(
            net,
            divide_ids=suffix(net.divide_ids),
            reach_ids=suffix(net.reach_ids),
            nexus_ids=suffix(net.nexus_ids),
        )
        domain = replace(
            study.domain,
            network=other,
            times=study.domain.times + offset,
            forcing=study.domain.forcing + 1,
        )
        return replace(
            study,
            domain=domain,
            gauges=tuple(
                replace(g, location_id=g.location_id + "0") for g in study.gauges
            ),
        )

    a, b = study, shifted(pd.DateOffset(years=9))
    check._check_separation(
        {"first": ([a], ["01", "02"]), "second": ([b], ["03", "04"])}
    )
    with pytest.raises(ValueError, match="overlap"):
        check._check_separation(
            {"first": ([a], ["01", "02"]), "second": ([a], ["03", "04"])}
        )
    w = upstream_weights([a, b])
    torch.testing.assert_close(
        w, torch.block_diag(upstream_weights([a]), upstream_weights([b]))
    )
    model = tr.new_regional_model([a, b])
    rows = fit.warm_start(model, [a, b], 101)
    assert rows[0]["updates"] == 11
    with pytest.raises(ValueError, match="month, day and hour"):
        fit.warm_start(model, [a, shifted(pd.Timedelta(hours=1))], 101)


def test_simulated_filters_recover_delays_and_keep_gauge_order(check, tmp_path):
    import response_fit as fit

    x = np.random.default_rng(3).random((2, 500))
    reference = np.zeros((2, fit.TAPS))
    reference[0, [0, 6]] = [0.1, 0.9]
    reference[1, [2, 15]] = [0.6, 0.4]
    q = np.stack([np.convolve(v, k)[: len(v)] for v, k in zip(x, reference)])
    folder = tmp_path / "runoff"
    folder.mkdir()
    ids = ["11143250", "11143200"]
    np.savez(folder / "coast.npz", gauge=ids, a=x, q=q)
    recovered = check._fit_filters({"coast": ([], ids)}, tmp_path)
    np.testing.assert_allclose(recovered, reference, atol=1e-10)
    with pytest.raises(ValueError, match="gauge order"):
        check._fit_filters({"coast": ([], ids[::-1])}, tmp_path)
    with pytest.raises(ValueError, match="inactive"):
        fit.estimate_filters(x, np.zeros_like(x))


def test_filter_uses_previous_week_and_backpropagates_through_it(check):
    import response_fit as fit

    depth = (
        torch.arange(2 * (fit.CONTEXT + 5), dtype=torch.double)
        .reshape(2, -1)
        .requires_grad_()
    )
    taps = torch.zeros((2, fit.TAPS), dtype=torch.double)
    taps[0, [1, 4]] = torch.tensor([0.25, 0.75], dtype=torch.double)
    taps[1, 0] = 1
    p = fit._filtered_depth(depth, torch.eye(2, dtype=torch.double), taps)
    expected = torch.stack(
        (0.25 * depth[0, 167:172] + 0.75 * depth[0, 164:169], depth[1, 168:])
    )
    torch.testing.assert_close(p, expected)
    p[0, 0].backward()
    expected_grad = torch.zeros_like(depth)
    expected_grad[0, 167] = 0.25
    expected_grad[0, 164] = 0.75
    torch.testing.assert_close(depth.grad, expected_grad)


def test_refinement_replays_context_and_restores_dropout(study, check, monkeypatch):
    import response_fit as fit

    monkeypatch.setattr(fit, "REFINEMENT", 2)
    monkeypatch.setattr(fit, "CONTEXT", 4)
    monkeypatch.setattr(fit, "TAPS", 3)
    monkeypatch.setattr(tr, "CHUNK_HOURS", 7)
    taps = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    model = study.new_model()
    before = model.digest()
    history = fit.refine(model, [study], 101, taps)
    assert len(history) == 2
    assert before != model.digest()
    assert model.network.dropout.training
    with pytest.raises(ValueError, match="kernel"):
        fit.refine(model, [study], 101, taps * 2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA routing")
def test_short_nested_benchmark_saves_the_scored_model(
    study, check, monkeypatch, tmp_path
):
    import response_fit as fit

    # Keep the actual LSTM, CUDA solver, NNLS fit and both frozen replays.
    for module in (fit, check):
        monkeypatch.setattr(module, "PASSES", 2)
        monkeypatch.setattr(module, "REFINEMENT", 1)
        monkeypatch.setattr(module, "TAPS", 3)
    monkeypatch.setattr(fit, "CONTEXT", 4)
    monkeypatch.setattr(tr, "CHUNK_HOURS", 19)
    output = tmp_path / "experiment"
    gauges = ["00000001", "00000002"]
    scores = check._experiment({"nested": ([study], gauges)}, output, 101)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["gauges"] == 2
    assert summary["passed"] == int(scores.passed.sum())
    assert summary["median_nse"] == pytest.approx(scores.nse.median())
    assert scores.gauge.tolist() == gauges
    assert scores.valid.tolist() == [76, 72]
    assert pd.read_csv(output / "warm_start.csv").updates.tolist() == [4, 4]
    assert pd.read_csv(output / "refinement.csv").updates.tolist() == [4]
    taps = pd.read_csv(output / "travel_time.csv", dtype={"gauge": str})
    assert taps.gauge.tolist() == gauges
    np.testing.assert_allclose(taps.iloc[:, 1:].sum(axis=1), 1)
    model = tr.new_regional_model([study])
    for stage in ("runoff", "refined"):
        directory = output / stage
        model.load_state_dict(torch.load(directory / "model.pt", weights_only=True))
        table = pd.read_csv(directory / "scores.csv")
        assert table.model.tolist() == [model.digest().hex()] * len(gauges)
        with np.load(directory / "nested.npz") as sim:
            assert sim["gauge"].tolist() == gauges
            actual, routed = sim["y"], sim["q"]
            np.testing.assert_allclose(
                table.nse,
                1
                - np.nanmean((actual - routed) ** 2, axis=1)
                / np.nanvar(actual, axis=1),
            )
    assert summary["digest"] == model.digest().hex()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_response_restarts_before_replay_and_during_refinement(
    study, check, tmp_path, monkeypatch, device
):
    import owp_response as response
    from verify_coastal_holdout import _check_fit, _source

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    fit = response.fit
    monkeypatch.setattr(fit, "PASSES", 4)
    monkeypatch.setattr(fit, "REFINEMENT", 2)
    monkeypatch.setattr(fit, "MILESTONES", (2, 4, 6))
    monkeypatch.setattr(fit, "TAPS", 3)
    monkeypatch.setattr(fit, "CONTEXT", 4)
    monkeypatch.setattr(tr, "CHUNK_HOURS", 19)
    run = tmp_path / "restart"
    control = tmp_path / "uninterrupted"
    response.train_response([study], control, device=device)
    save = tr._save
    stops = [1, 4, 5]

    def interrupt(path, state):
        save(path, state)
        if stops and len(state["passes"]) == stops[0]:
            stops.pop(0)
            raise InterruptedError

    monkeypatch.setattr(tr, "_save", interrupt)
    for _ in range(3):
        with pytest.raises(InterruptedError):
            response.train_response([study], run, device=device)
    selected = response.train_response([study], run, device=device)
    assert selected == response.train_response([study], run, device=device)
    model, metadata, _, best = _source(run)
    _check_fit(run, response.completed_evaluations(run, metadata, 30), model, best)
    assert pd.read_csv(run / "history.csv").pass_count.tolist() == [2, 4, 6]
    assert (run / "travel_time.csv").read_bytes() == (
        control / "travel_time.csv"
    ).read_bytes()

    def fields(path):
        f = pd.read_csv(path)
        return f[[c for c in f if not c.endswith("seconds")]]

    for key in (
        "passes.csv",
        "history.csv",
        "validation_history.csv",
        "fitting_history.csv",
    ):
        pd.testing.assert_frame_equal(
            fields(run / key), fields(control / key), check_exact=True
        )
    assert _source(control)[0].digest() == model.digest()
