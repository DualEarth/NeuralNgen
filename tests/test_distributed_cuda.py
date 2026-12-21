"""CUDA local and routed training, restart behavior and CPU deployment."""

import json
from copy import deepcopy

import pandas as pd
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.data import Domain, Gauge, Study
from neuralngen.distributed.fabric import load_network, write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM


@pytest.fixture
def study(tmp_path):
    net = load_network(write_example_gpkg(tmp_path / "fabric.gpkg"))
    dates = pd.date_range("2000-01-01", periods=16, freq="h")
    hours = torch.arange(len(dates), dtype=torch.double)
    weather = torch.stack((hours % 5, hours + 280), dim=1)
    domain = Domain(
        net,
        dates,
        weather.expand(3, -1, -1),
        torch.tensor([[510, 60], [320, 47], [215, 21]], dtype=torch.double),
    )
    gauge = Gauge(net.reach_ids[-1], (2,), sum(net.area_km2))
    return Study(
        domain,
        (gauge,),
        (2 + hours / 5)[None, :],
        slice(2, 10),
        slice(10, 13),
        slice(13, 16),
    )


def test_invalid_training_device_fails_before_writing(study, tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        training.train(study, run, device="cuda")
    with pytest.raises(ValueError, match="CPU or CUDA"):
        training.train(study, run, device="meta")
    assert not run.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA LSTM")
def test_cuda_lateral_gradient_and_state(study):
    domain = study.domain
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(training.SEED)
        cpu = training.DistributedLSTM(study.new_model(), domain)
    gpu = training.DistributedLSTM(deepcopy(cpu.local).cuda(), domain)
    # Keep cuDNN in training mode to enable backward. Isolate device
    # differences by disabling the stochastic head mask on both paths.
    for system in (cpu, gpu):
        system.local.network.dropout.eval()
        output = system(domain.forcing[:, :4])
        state = output.state.detach()
        assert state.lstm[0].device == system.local.input_mean.device
        assert state.channel.depth.device.type == "cpu"
        assert state.channel.depth.dtype == torch.double
        result = system(domain.forcing[:, 4:7], state)
        assert result.discharge_m3s.device.type == "cpu"
        assert result.residual_m3.abs().max() < 1e-8
        result.discharge_m3s[-1].mean().backward()
    a, b = (m.local.network.lstm.weight_ih_l0.grad for m in (cpu, gpu))
    assert b.is_cuda and b.norm() > 0
    # cuDNN may use TF32 internally. Compare the directional error across
    # all gates, including weights whose analytic derivative is near zero.
    assert (a - b.cpu()).norm() < 1e-3 * a.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA LSTM")
def test_cuda_resume_and_cpu_bundle(study, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "CHUNK_HOURS", 4)
    monkeypatch.setattr(training.SaintVenant, "prepare_training", lambda self: False)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    full, split = tmp_path / "full", tmp_path / "split"
    training.train(study, full, epochs=2, device="cuda")
    training.train(study, split, epochs=1, device="cuda")
    with pytest.raises(ValueError, match="device"):
        training.train(study, split, epochs=2, resume=True)
    config = training.train(study, split, epochs=2, resume=True, device="cuda")
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(gpu, torch.cuda.get_rng_state())
    a, b = [
        torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
        for path in (full, split)
    ]
    assert (
        a["device"]
        == b["device"]
        == json.loads((split / "study.json").read_text())["device"]
    )
    assert a["device"].startswith("cuda:")
    assert a["history"][-1]["updates"] == 2
    for key in ("model", "optimizer", "rng", "cuda_rng"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    loaded = OWPLSTM.from_owp(config)
    assert loaded.input_mean.device.type == "cpu"
    model = training.DistributedLSTM(loaded, study.domain)
    scores = training.evaluate(model, study).metrics
    assert scores.nse.item() == pytest.approx(
        b["history"][b["best_epoch"] - 1]["median_nse"], abs=1e-12, rel=0
    )
    loss = (scores.rmse_m3s.item() / study.gauge_scales().item()) ** 2
    assert loss == pytest.approx(b["best_loss"], abs=1e-12, rel=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA LSTM")
def test_cuda_preflight_fallback_is_recorded_and_preserved(
    study, tmp_path, monkeypatch, caplog
):
    def unavailable(self, device):
        raise ImportError("no CUDA runtime compiler")

    run = tmp_path / "fallback"
    with monkeypatch.context() as m:
        m.setattr(training.SaintVenant, "prepare_cuda", unavailable)
        training.train(study, run, device="cuda", epochs=1)
    assert "Routing on CPU" in caplog.text
    metadata = json.loads((run / "study.json").read_text())
    assert metadata["device"].startswith("cuda")
    assert metadata["routing_device"] == "cpu"
    assert metadata["objective"] == "normalized_routed_discharge_mse"
    assert metadata["head_dropout"] == 0.1
    assert metadata["selection"] == "minimum_validation_loss"
    assert metadata["gauge_scales_m3s"] == pytest.approx(study.gauge_scales().tolist())
    monkeypatch.setattr(
        training.SaintVenant,
        "prepare_cuda",
        lambda *args: pytest.fail("backend switched on resume"),
    )
    training.train(study, run, device="cuda", epochs=2, resume=True)
    assert pd.read_csv(run / "history.csv").routing_device.tolist() == ["cpu", "cpu"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA routing")
def test_resume_never_silently_switches_hydraulic_backend(study, tmp_path, monkeypatch):
    pytest.importorskip("cuda.bindings")
    run = tmp_path / "cuda"
    training.train(study, run, device="cuda", epochs=1)
    assert json.loads((run / "study.json").read_text())["routing_device"].startswith(
        "cuda"
    )
    original = (run / "latest.pt").read_bytes()

    def unavailable(self, device):
        raise RuntimeError("CUDA launch failed")

    monkeypatch.setattr(training.SaintVenant, "prepare_cuda", unavailable)
    with pytest.raises(RuntimeError, match="Cannot restore"):
        training.train(study, run, device="cuda", epochs=2, resume=True)
    assert (run / "latest.pt").read_bytes() == original
