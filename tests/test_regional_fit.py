"""Check the regional restart, long states and frozen outlet decision end to end."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed import travel
from neuralngen.distributed.data import Domain, Study, _gauges
from neuralngen.distributed.diagnostics import SKILL_SELECTION
from neuralngen.distributed.fabric import load_network, write_example_gpkg


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import owp_regional

    monkeypatch.setattr(tr, "CHUNK_HOURS", 9)
    monkeypatch.setattr(travel, "HORIZON", 7)
    monkeypatch.setattr(owp_regional, "CONTEXT", 8)
    monkeypatch.setattr(owp_regional, "MILESTONES", (1, 3))
    return owp_regional


@pytest.fixture
def example(tmp_path):
    net = load_network(write_example_gpkg(tmp_path / "region.gpkg"))
    times = pd.date_range("2008-12-01", periods=61, freq="h")
    t = torch.arange(len(times), dtype=torch.double)
    rain = torch.stack((t % 5, t % 7 + 270), dim=1)
    attr = torch.tensor([[400.0, 9.0], [200.0, 6.0], [310.0, 2.0]], dtype=torch.double)
    domain = Domain(net, times, rain.expand(len(attr), -1, -1), attr)
    g = _gauges(net, {"wb-3"}, None)
    y = (t % 7)[None]
    y[:, 20:29] = torch.nan
    return Study(domain, g, y, slice(12, 47), slice(47, 56), slice(56, 61))


def responses(study, channel):
    assert channel.proposal_factor == 0.995
    k = torch.zeros((3, 3, 7), dtype=torch.double)
    k[:, 0, 4] = 1.0
    k[:, 1, 2] = 1.0
    k[:, 2, 0] = 1.0
    return k, [{"location_id": study.gauges[0].location_id, "test": True}]


def test_chronological_context_counts_time_once(protocol, example):
    p = protocol
    region = p.RegionalStudy([example], response_recipe=p.recipe())
    kernels, _ = responses(example, region.systems[0].channel)
    panel = p.Panel(region, kernels)
    model = region.local.eval()
    assert [cut.stop - cut.start for cut in panel.windows] == [8, 9, 9, 9]
    assert panel.labels[1] is None
    assert region.recipe["gauge_offset_mm_h"] == p.OFFSET
    torch.testing.assert_close(
        region.scales[0], panel.scale[:, 0] * example._gauge_areas() / 3.6
    )
    state = panel.initial_state(model)
    with torch.no_grad():
        continuous, _ = model(
            example.domain.forcing[:, : example.train.stop], panel.attributes
        )
    for cut in panel.windows:
        q, state = panel.advance(model, cut, state)
        assert not any(v.requires_grad for v in state)
        assert q.requires_grad
        expected = panel.router(continuous[:, : cut.stop], cut.stop - cut.start)
        torch.testing.assert_close(q, expected, rtol=1.0e-5, atol=1.0e-7)
        _, boundary = model(
            example.domain.forcing[:, : cut.stop - p.CONTEXT], panel.attributes
        )
        torch.testing.assert_close(state, boundary, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_restores_pass_and_unscored_boundary(
    protocol, example, tmp_path, monkeypatch, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from owp_response import completed_evaluations
    from verify_coastal_holdout import _check_fit, _source

    p = protocol
    monkeypatch.setattr(travel, "calibrate", responses)
    baseline = tmp_path / "control"
    retry = tmp_path / "retry"
    p.train_regional([example], baseline, device=device)
    original = tr._save
    stops = [0, 1, 2]

    def interrupt(path, state):
        original(path, state)
        if stops and "travel" in state and len(state["passes"]) == stops[0]:
            stops.pop(0)
            raise InterruptedError

    monkeypatch.setattr(tr, "_save", interrupt)
    for _ in range(3):
        with pytest.raises(InterruptedError):
            p.train_regional([example], retry, device=device)
    winner = p.train_regional([example], retry, device=device)
    assert winner == p.train_regional([example], retry, device=device)
    model, meta, _, best = _source(retry)
    assert best["selection"] == meta["selection"] == SKILL_SELECTION
    assert completed_evaluations(retry, meta, 30) == 2
    _check_fit(retry, 2, model, best)
    assert (retry / "runoff_audit-002.csv").is_file()
    assert (retry / "travel_response.csv").is_file()
    import json

    review = json.loads((retry / "handoff.json").read_text())
    assert review["selected_epoch"] == best["epoch"]
    assert review["model_sha256"] == model.digest().hex()
    assert len(review["local_model_files"]) == 3
    assert all((retry / path).is_file() for path in review["local_model_files"])
    assert len(pd.read_csv(retry / "review_divides.csv")) == review["review_divides"]
    assert pd.read_csv(retry / "source_audit.csv").divides.sum() == 3
    assert (retry / "best.json").read_bytes() == (baseline / "best.json").read_bytes()
    ck, base = [
        torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        for folder in (retry, baseline)
    ]
    assert [row["updates"] for row in ck["passes"]] == [3] * 3
    for number in range(1, 4):
        file = f"training_signal-{number:03d}.csv"
        assert (retry / file).read_bytes() == (baseline / file).read_bytes()
        table = pd.read_csv(retry / file)
        assert table.observed_windows.tolist() == [3, 3, 3]
        assert (table.signal_windows >= table.positive_signal_windows).all()
    for key, v in base["model"].items():
        assert torch.equal(ck["model"][key], v)
    # A test label may change. A validation label may not.
    labels = example.observed.clone()
    labels[:, example.test] += 20.0
    assert winner == p.train_regional(
        [replace(example, observed=labels)], retry, device=device
    )
    labels[:, example.validation] += 2.0
    with pytest.raises(ValueError, match="changed"):
        p.train_regional([replace(example, observed=labels)], retry, device=device)


def test_training_signal_distinguishes_silence_from_missing_data(protocol, example):
    # The mask applies at the outlet. A positive earlier runoff pulse with a
    # gradient at the outlet still receives credit in this target window.
    area = torch.tensor([[0.2, 0.3, 0.0], [0.0, 0.0, 1.0]], dtype=torch.double)
    audit = protocol.SignalAudit(area)
    raw = torch.tensor([[0.3, -1.0], [-1.0, 0.2], [1.0, 0.1]], requires_grad=True)
    x = raw.clamp_min(0.0)
    y = torch.tensor([[5.0, torch.nan], [torch.nan, torch.nan]], dtype=torch.double)
    audit.observe(x, y)
    (x[0, 0] + x[1, 0] + x[1, 1] * 1e-10).backward()
    torch.testing.assert_close(
        raw.grad, torch.tensor([[1.0, 0.0], [0.0, 1e-10], [0.0, 0.0]])
    )
    assert audit.observed.tolist() == [1, 1, 0]
    assert audit.sensitive.tolist() == [1, 1, 0]
    assert audit.active.tolist() == [1, 0, 0]
    assert audit.depth.tolist() == [5.0, 5.0, 0.0]
    assert audit.unreached.tolist() == [0.0, 5.0, 0.0]
    with pytest.raises(ValueError, match="disjoint"):
        protocol.SignalAudit(torch.ones_like(area))


def test_initial_checkpoint_is_atomic(protocol, example, tmp_path, monkeypatch):
    run = tmp_path / "initial"
    region = protocol.RegionalStudy([example], response_recipe=protocol.recipe())
    with monkeypatch.context() as patch:

        def fail(path, payload):
            raise InterruptedError

        patch.setattr(tr, "_save", fail)
        with pytest.raises(InterruptedError):
            protocol._open(run, region)
        assert not run.exists()
    assert protocol._open(run, region)["epoch"] == 0
    assert (run / "study.json").is_file() and (run / "latest.pt").is_file()


def test_frozen_grouping_limits_graph_memory_and_preserves_order():
    from types import SimpleNamespace

    def build(cells, memory=16):
        mesh = None if memory == 0 else SimpleNamespace(total_memory=memory * 1024**3)
        ch = SimpleNamespace(dx=torch.zeros(cells), _cuda_mesh=mesh)
        return SimpleNamespace(channel=ch)

    systems = [build(600)] * 41
    assert list(tr._groups(systems, frozen=True)) == [slice(0, 41)]
    assert next(tr._groups(systems)) == slice(0, 6)
    assert next(tr._groups([build(600, 4)] * 41, frozen=True)) == slice(0, 6)
    assert list(tr._groups([build(600, 0)] * 2, frozen=True)) == [
        slice(0, 1),
        slice(1, 2),
    ]
    large = [build(2000)] * 20
    assert list(tr._groups(large, frozen=True)) == [slice(0, 16), slice(16, 20)]


def test_compact_forcing_preserves_spatial_rows_and_training(protocol, example):
    from types import SimpleNamespace

    p = protocol
    dense = example.domain.forcing.clone()
    wet = dense.clone()
    wet[:, :, 0] += torch.tensor([2, 1, 3])[:, None]
    out = replace(example, domain=replace(example.domain, forcing=wet))
    materialized = replace(example, domain=replace(example.domain, forcing=dense))
    r = p.RegionalStudy([example], response_recipe=p.recipe())
    curves, _ = responses(example, r.systems[0].channel)
    mixed = SimpleNamespace(
        first=example, device=r.device, studies=[example, out, example]
    )
    sample = p.Panel(mixed, curves.repeat(1, 3, 1))
    assert sample.weather.shape == (5, example.train.stop, 2)
    assert sample.weather_index.tolist() == [0, 0, 0, 1, 2, 3, 4, 4, 4]
    w = slice(3, 20)
    torch.testing.assert_close(
        sample.forcing(w), torch.cat([dense, wet, dense])[:, w], atol=0, rtol=0
    )

    a = p.Panel(r, curves)
    b = p.Panel(p.RegionalStudy([materialized], response_recipe=p.recipe()), curves)
    assert len(a.weather) == 1 and b.weather_index is None
    assert a.weather.nbytes * 3 == b.weather.nbytes
    from copy import deepcopy

    def run(panel):
        # Restore identical dropout masks before comparing updates.
        with torch.random.fork_rng(devices=[]):
            m = deepcopy(r.local)
            step = panel.fit_pass(m, torch.optim.Adam(m.parameters()), 1)
            return m.state_dict(), step["mean_loss"]

    left, l1 = run(a)
    right, l2 = run(b)
    assert l1 == l2
    for key in left:
        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)


def test_cannot_resume_regional_fit_after_backend_drift(
    protocol, example, tmp_path, monkeypatch
):
    import json

    run = tmp_path / "pending"

    def stop(*args):
        raise InterruptedError

    monkeypatch.setattr(travel, "calibrate", stop)
    with pytest.raises(InterruptedError):
        protocol.train_regional([example], run, device="cpu")
    study = run / "study.json"
    original = study.read_text()
    for key, bad in (
        ("routing_device", "cuda:0"),
        ("device", "cuda:0"),
        ("cudnn_rnn_precision", "tf32"),
    ):
        study.write_text(json.dumps({**json.loads(original), key: bad}))
        with pytest.raises(ValueError, match="Regional devices"):
            protocol.train_regional([example], run, device="cpu")
    study.write_text(original)
    path = run / "latest.pt"
    ck = torch.load(path, weights_only=True, map_location="cpu")
    del ck["cudnn_rnn_precision"]
    torch.save(ck, path)
    with pytest.raises(ValueError, match="recurrent precision"):
        protocol.train_regional([example], run, device="cpu")
