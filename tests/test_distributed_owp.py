"""Independent gate calculations, deployment bundles and NOAA-OWP parity."""

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ruamel.yaml import YAML

from neuralngen.distributed.owp import OWPLSTM


@pytest.fixture
def model():
    # Isolate parameter initialization from randomness in other model tests.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(917)
        return OWPLSTM(
            input_mean=[0.1, 284.5, 710.0, 47.5],
            input_std=[0.8, 8.0, 450.0, 20.0],
            output_mean=0.3,
            output_std=0.2,
            hidden_size=5,
        ).eval()


@pytest.fixture
def inputs():
    return torch.tensor(
        [[[0.0, 290], [7.5, 288], [0.0, 290]], [[2.0, 263], [1.0, 275], [2.0, 279]]]
    ), torch.tensor([[130.0, 18.0], [2020.0, 93.0]])


def test_gate_and_scaler_order():
    # Fixed half-open gates, one hidden unit. This catches symmetric mistakes
    # in channel ordering or standardization that a round trip cannot detect.
    model = OWPLSTM([1, 270, 5, 4], [1, 2, 3, 4], 0.1, 0.5, 1).eval().double()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.network.lstm.weight_ih_l0[2] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        model.network.head.weight.fill_(1)
    forcing = torch.tensor([[[1, 276], [2, 270]]])
    attrs = torch.tensor([[2, 6]])
    runoff, (h, c) = model(forcing, attrs)
    # Scaled rows are (0, 3, -1, 0.5) and (1, 0, -1, 0.5).
    cell_0 = 0.5 * math.tanh(0.5)
    cell_1 = 0.5 * cell_0
    assert c.item() == pytest.approx(cell_1)
    assert h.item() == pytest.approx(0.5 * math.tanh(cell_1))
    assert runoff[0].tolist() == pytest.approx(
        [0.1 + 0.25 * math.tanh(cell) for cell in (cell_0, cell_1)]
    )


def test_chunk_states_and_permutation(model, inputs):
    weather, attrs = inputs
    expected, states = model(weather, attrs)
    assert expected.shape == (2, 3)
    assert all(x.shape == (1, 2, 5) for x in states)
    first, carry = model(weather[:, :2], attrs)
    last, result = model(
        weather.flip(0)[:, 2:], attrs.flip(0), tuple(x.flip(1) for x in carry)
    )
    torch.testing.assert_close(torch.cat([first, last.flip(0)], dim=1), expected)
    for actual, reference in zip(result, states):
        torch.testing.assert_close(actual.flip(1), reference)
    for i in range(2):
        site, _ = model(weather[i : i + 1], attrs[i : i + 1])
        torch.testing.assert_close(site[0], expected[i])


def test_backward_across_state_and_signed_head(model, inputs):
    weather, attrs = inputs
    weather.requires_grad_()
    _, carry = model(weather[:, :2], attrs)
    with torch.no_grad():
        model.network.head.bias.fill_(-4)
    signed, _ = model.signed_runoff(weather[:, 2:], attrs, carry)
    runoff, _ = model(weather[:, 2:], attrs, carry)
    assert signed.max() < 0 and (runoff == 0).all()
    signed.square().sum().backward()
    assert torch.count_nonzero(weather.grad[:, :2])
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_relocatable_bundle_and_export_safeguards(model, tmp_path, inputs):
    target = tmp_path / "epoch 17"
    config = model.export_owp(target, epoch=17)
    with pytest.raises(FileExistsError):
        model.export_owp(target, epoch=17)
    assert config == target / "config.yml"
    weights = torch.load(target / "model_epoch017.pt", weights_only=True)
    assert {"head.net.0.weight", "head.net.0.bias"} <= weights.keys()
    relocated = target.rename(tmp_path / "moved")
    random_state = torch.get_rng_state()
    copy = OWPLSTM.from_owp(relocated / "config.yml")
    assert torch.equal(torch.get_rng_state(), random_state)
    assert not copy.training
    assert copy.source_files == (
        relocated / "config.yml",
        relocated / "train_data/train_data_scaler.yml",
        relocated / "model_epoch017.pt",
    )
    assert copy.digest() == model.digest()
    torch.testing.assert_close(model.state_dict(), copy.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(model(*inputs), copy(*inputs))


@pytest.mark.parametrize(
    "key,value",
    [
        ("epochs", 0),
        ("hidden_size", True),
        ("target_variables", ["QObs(mm/d)"]),
        ("dynamic_inputs", ["TMP_2maboveground", "APCP_surface"]),
        ("static_attributes", ["slope_mean", "elev_mean"]),
        ("output_activation", "relu"),
    ],
)
def test_bundle_rejects_incompatible_contract(key, value, model, tmp_path):
    config = model.export_owp(tmp_path / "model")
    yaml = YAML(typ="safe")
    cfg = yaml.load(config)
    cfg[key] = value
    yaml.dump(cfg, config)
    with pytest.raises(ValueError, match=key):
        OWPLSTM.from_owp(config)


@pytest.mark.parametrize("name", ["QObs(mm/hr)", "qobs_mm_per_hour"])
def test_reference_bmi_hourly_target_spellings_roundtrip_canonically(
    name, model, tmp_path
):
    config = model.export_owp(tmp_path / "model")
    for path in (config, config.parent / "train_data/train_data_scaler.yml"):
        path.write_text(path.read_text().replace("QObs(mm/h)", name))
    imported = OWPLSTM.from_owp(config)
    assert imported.digest() == model.digest()
    exported = imported.export_owp(tmp_path / "canonical")
    assert YAML(typ="safe").load(exported)["target_variables"] == ["QObs(mm/h)"]


def test_scaler_rejects_boolean_moments(model, tmp_path):
    config = model.export_owp(tmp_path / "model")
    path = config.parent / "train_data/train_data_scaler.yml"
    yaml = YAML(typ="safe")
    data = yaml.load(path)
    data["attribute_stds"]["slope_mean"] = True
    yaml.dump(data, path)
    with pytest.raises(ValueError, match="numeric scalar"):
        OWPLSTM.from_owp(config)


def test_invalid_scalers_and_shapes(model, inputs):
    with pytest.raises(ValueError, match="input_std"):
        OWPLSTM([0] * 4, [1, 2, 0, 1], 1, 2)
    with pytest.raises(ValueError, match="output_std"):
        OWPLSTM([0] * 4, [1] * 4, 1, np.nan)
    weather, attrs = inputs
    with pytest.raises(ValueError, match="forcing"):
        model(weather[:, :0], attrs)
    with pytest.raises(ValueError, match="attributes"):
        model(weather, attrs[:1])
    with pytest.raises(ValueError, match="hidden"):
        model(weather, attrs, (torch.zeros(2, 5), torch.zeros(2, 5)))


def test_invalid_buffer_does_not_publish(model, tmp_path):
    model.output_std.zero_()
    with pytest.raises(ValueError, match="output_std"):
        model.export_owp(tmp_path / "broken")
    assert not (tmp_path / "broken").exists()


def test_invalid_weights(model, tmp_path):
    path = model.export_owp(tmp_path / "model")
    weights = path.parent / "model_epoch001.pt"
    state = torch.load(weights, weights_only=True)
    state["head.net.0.bias"].fill_(torch.nan)
    torch.save(state, weights)
    with pytest.raises(ValueError, match="head.net.0.bias"):
        OWPLSTM.from_owp(path)


@pytest.mark.skipif(
    not os.getenv("OWP_LSTM_ROOT"),
    reason="Set OWP_LSTM_ROOT to a trusted NOAA-OWP lstm clone for interoperability checks",
)
def test_installed_owp_hourly_bmi(tmp_path, monkeypatch):
    """Use NOAA's own 24 h sample, held states, signed head and deployment BMI."""
    import h5py

    root = Path(os.environ["OWP_LSTM_ROOT"]).resolve()
    monkeypatch.syspath_prepend(str(root))
    from lstm import bmi_lstm

    assert root in Path(bmi_lstm.__file__).resolve().parents
    # This deliberately repeats upstream's NLDAS sample values, which appear
    # to be Celsius. The trained AORC input for real forecasts must be kelvin.
    # OWP's published test resolves relative paths from its tests directory.
    monkeypatch.chdir(root / "tests")
    bmi_path = root / "bmi_config_files/02064000_nh_NLDAS_hourly.yml"
    yaml = YAML(typ="safe")
    cfg = yaml.load(bmi_path)
    model = OWPLSTM.from_owp(cfg["train_cfg_file"])
    with h5py.File(root / "data/usgs-streamflow-nldas_hourly.nc") as nc:
        basin = list(nc["basin"].asstr()[:]).index("02064000")
        forcing = np.column_stack(
            [nc[name][basin, :24] for name in ("total_precipitation", "temperature")]
        )
    static = torch.tensor([[cfg["elev_mean"], cfg["slope_mean"]]], dtype=torch.float64)
    runoff, (hidden, cell) = model(torch.from_numpy(forcing).unsqueeze(0), static)
    assert (runoff == 0).any() and (runoff > 0).any()

    # Compare both the original artifact and a freshly exported one against
    # the unmodified upstream implementation. No local BMI wrapper here.
    exported = model.export_owp(tmp_path / "export", epoch=11)
    cfg["train_cfg_file"] = str(exported)
    exported_config = tmp_path / "bmi.yml"
    yaml.dump(cfg, exported_config)
    for config in (bmi_path, exported_config):
        instance = bmi_lstm.bmi_LSTM()
        instance.initialize(str(config))
        actual = []
        for row in forcing:
            instance.set_value(
                "atmosphere_water__liquid_equivalent_precipitation_rate", row[:1]
            )
            instance.set_value("land_surface_air__temperature", row[1:])
            instance.update()
            depth = instance.get_value_ptr("land_surface_water__runoff_depth")[0]
            actual.append(depth * 1000)
            flow = instance.get_value_ptr("land_surface_water__runoff_volume_flux")[0]
            assert flow == pytest.approx(actual[-1] * cfg["area_sqkm"] / 3.6)
        member = instance.ensemble_members[0]
        torch.testing.assert_close(hidden, member.h_t, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(cell, member.c_t, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(runoff.detach().numpy()[0], actual, atol=1e-6)
        instance.finalize()


def test_dry_site_scalers_keep_numeric_types_in_yaml_11(tmp_path):
    model = OWPLSTM([1e-5, 280, -1e-6, 0.1], [1e-6, 2, 100, 0.1], 1e-5, 1e-6)
    config = model.export_owp(tmp_path / "dry")
    scaler = config.parent / "train_data/train_data_scaler.yml"
    text = scaler.read_text()
    assert "1.0e-05" in text
    copy = OWPLSTM.from_owp(config)
    for name, expected in model.named_buffers():
        assert torch.equal(copy.get_buffer(name), expected)
    # This is the loader used by the original NOAA BMI.
    reader = pytest.importorskip("yaml")
    data = reader.safe_load(text)
    assert data["xarray_feature_center"]["data_vars"]["QObs(mm/h)"]["data"] == 1e-5
    assert data["xarray_feature_scale"]["data_vars"]["QObs(mm/h)"]["data"] == 1e-6
    assert data["attribute_means"]["elev_mean"] == -1e-6
