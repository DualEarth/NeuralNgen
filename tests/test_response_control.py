"""Lumped comparison for the regional runoff fitting procedure."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.data import Domain, Study, _gauges
from neuralngen.distributed.fabric import load_network, write_example_gpkg


@pytest.fixture
def control(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import owp_pilot_control

    return owp_pilot_control


@pytest.fixture
def sources(tmp_path):
    net = load_network(write_example_gpkg(tmp_path / "snow.gpkg"))
    dates = pd.date_range("2009-01-01", periods=36, freq="h")
    t = torch.arange(len(dates), dtype=torch.double)
    weather = torch.stack((t % 3, 265 + t % 19), dim=1)
    terrain = torch.tensor([[400, 2], [220, 3], [300, 5]], dtype=torch.double)
    (gauge,) = _gauges(net, {"wb-3"}, None)
    studies = []
    for i in range(2):
        domain = Domain(net, dates, (weather + i).expand(3, -1, -1), terrain + i)
        discharge = (t % (6 + i)).unsqueeze(0)
        discharge[0, [8, 26 + i]] = torch.nan
        studies.append(
            Study(
                domain,
                (replace(gauge, location_id=f"outlet-{i}"),),
                discharge,
                slice(4, 24),
                slice(24, 31),
                slice(31, 36),
            )
        )
    return studies


def test_response_control_matches_passes_and_uses_identity(
    control, sources, monkeypatch
):
    fit = control.response_fit
    saved = []

    def inspect(model, period, seed, x, a, weights, targets, kernels, *, on_pass):
        assert period == sources[0].train
        assert x.shape == (2, period.stop, 2)
        assert seed == training.SEED
        torch.testing.assert_close(weights, torch.eye(2, dtype=torch.double))
        torch.testing.assert_close(
            targets,
            torch.cat([s.observed_depth()[:, period] for s in sources]),
            equal_nan=True,
        )
        if kernels is None:
            assert not saved
            passes = fit.PASSES
        else:
            assert len(saved) == 2
            np.testing.assert_array_equal(kernels[:, 0], 1)
            np.testing.assert_array_equal(kernels[:, 1:], 0)
            passes = fit.REFINEMENT
        for step in range(1, passes + 1):
            if step in (passes // 2, passes):
                with torch.no_grad():
                    model.network.head.bias.add_(0.1)
            on_pass({"pass": step}, None, None)
            if step == passes or (kernels is None and step == passes // 2):
                saved.append(model.digest())

    monkeypatch.setattr(fit, "_fit_arrays", inspect)
    model, history = control.fit_response_control(sources, "cpu")
    assert history.epoch.tolist() == [1, 2, 3]
    assert history.pass_count.tolist() == [72, 144, 162]
    assert model.digest() == saved[history.validation_loss.idxmin()]
    assert model.input_mean.device.type == "cpu" and not model.training


def test_response_control_replays_validation_and_excludes_test(
    control, sources, monkeypatch
):
    fit = control.response_fit
    monkeypatch.setattr(training, "CHUNK_HOURS", 5)
    monkeypatch.setattr(fit, "PASSES", 2)
    monkeypatch.setattr(fit, "REFINEMENT", 1)
    monkeypatch.setattr(fit, "MILESTONES", (1, 2, 3))
    monkeypatch.setattr(fit, "CONTEXT", 4)
    monkeypatch.setattr(fit, "TAPS", 3)
    model, history = control.fit_response_control(sources, "cpu")
    weather, terrain = control._inputs(sources)
    torch.testing.assert_close(model.input_mean[:2], weather[:, 4:24].mean((0, 1)))
    torch.testing.assert_close(model.input_mean[2:], terrain.mean(0))
    losses = []
    for s, series in zip(sources, control.predict_control(model, sources)):
        errors = (series.predicted_m3s - series.observed_m3s).iloc[:7]
        losses.append((errors**2).mean() / s.gauge_scales().item() ** 2)
    assert history.validation_loss.min() == pytest.approx(np.mean(losses))
    for s in sources:
        s.observed[:, s.test] *= 1000
        s.domain.forcing[0, s.test] += 1000
    other, repeated = control.fit_response_control(sources, "cpu")
    assert other.digest() == model.digest()
    pd.testing.assert_frame_equal(history, repeated, check_exact=True)
