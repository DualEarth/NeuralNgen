"""Exercise the same scalar array and clock interface as Bmi_Py_Adapter."""

import hashlib
import importlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed.owp import OWPLSTM

bmipy = pytest.importorskip("bmipy")
bmi = importlib.import_module("neuralngen.distributed.bmi")


@pytest.fixture
def example(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(101)
        model = OWPLSTM([1, 273, 100, 3], [2, 4, 30, 2], 1, 0.5, hidden_size=4).eval()
    model_config = model.export_owp(tmp_path / "bundle")
    records = [
        {"divide_id": "cat-1", "area_sqkm": 12, "elev_mean": 99, "slope_mean": 2},
        {"divide_id": "cat-10", "area_sqkm": 4.5, "elev_mean": 125, "slope_mean": 5},
    ]
    times = pd.date_range("2020-02-29 21:00", periods=4, freq="h", tz="UTC")
    forcing = np.array(
        [
            [[0.01, 273.123], [0.22, 274], [1.78, 275], [1.18, 276]],
            [[2.7, 280], [2.1, 279], [0.18, 276], [0.04, 272]],
        ]
    )
    return model, model_config, records, times, forcing


def test_ngen_driver_preserves_independent_state_and_units(example, tmp_path):
    model, model_config, records, times, forcing = example
    path = bmi.write_realization(
        tmp_path / "ngen", model_config, records, times, forcing
    )
    realization = json.loads(path.read_text())
    site = json.loads((path.parent / "bmi/cat-1.json").read_text())
    assert site["start_time"] == realization["time"]["start_time"]
    assert site["model_sha256"] == model.digest().hex()
    assert realization["time"] == {
        "start_time": "2020-02-29 21:00:00",
        "end_time": "2020-03-01 00:00:00",
        "output_interval": 3600,
    }
    (formulation,) = realization["global"]["formulations"]
    assert formulation["name"] == "bmi_python"
    params = formulation["params"]
    assert params["main_output_variable"] == bmi.DEPTH
    module, _, name = params["python_type"].rpartition(".")
    cls = getattr(importlib.import_module(module), name)
    provider = realization["global"]["forcing"]
    drivers = []
    units = {
        bmi.PRECIPITATION: "mm h-1",
        bmi.TEMPERATURE: "K",
        bmi.DEPTH: "m",
        bmi.DISCHARGE: "m3 s-1",
    }
    for record in records:
        key = record["divide_id"]
        pattern = re.compile(provider["file_pattern"].replace("{{id}}", key))
        (csv,) = (
            p for p in Path(provider["path"]).iterdir() if pattern.fullmatch(p.name)
        )
        data = pd.read_csv(csv)
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(pd.to_datetime(data.Time, utc=True)),
            times,
            check_names=False,
        )
        driver = cls()
        assert isinstance(driver, bmipy.Bmi)
        driver.initialize(params["init_config"].replace("{{id}}", key))
        assert driver.get_start_time() == driver.get_current_time() == 0
        assert driver.get_time_units() == "s"
        assert driver.get_time_step() == 3600
        assert driver.get_end_time() == len(times) * 3600
        assert driver.get_input_var_names() == (bmi.PRECIPITATION, bmi.TEMPERATURE)
        assert driver.get_output_var_names() == (bmi.DISCHARGE, bmi.DEPTH)
        assert driver.get_input_item_count() == driver.get_output_item_count() == 2
        for var, unit in units.items():
            assert driver.get_var_units(var) == unit
            assert driver.get_var_type(var) == "float64"
            assert driver.get_var_itemsize(var) == driver.get_var_nbytes(var) == 8
            assert driver.get_var_grid(var) == 0
            assert driver.get_var_location(var) == "node"
        drivers.append((driver, data, driver.get_value_ptr(bmi.DEPTH)))
    assert drivers[0][0]._model is drivers[1][0]._model
    with torch.no_grad():
        attrs = torch.tensor([[99.0, 2.0], [125.0, 5.0]], dtype=torch.float64)
        expected, _ = model(torch.from_numpy(forcing), attrs)
    # Swap visit order each hour to catch accidental cross-divide state sharing.
    for t in range(len(times)):
        for i in [1, 0] if t % 2 else [0, 1]:
            driver, data, ptr = drivers[i]
            for var in driver.get_input_var_names():
                field = (
                    f"{params['variables_names_map'][var]}[{driver.get_var_units(var)}]"
                )
                driver.set_value(var, np.array([data.loc[t, field]], dtype=np.float64))
            driver.update()
            assert driver.get_current_time() == (t + 1) * 3600
            assert driver.get_value_ptr(bmi.DEPTH) is ptr
            assert ptr[0] == pytest.approx(expected[i, t].item() / 1000, rel=1e-6)
            out = np.empty(1)
            assert driver.get_value(bmi.DISCHARGE, out) is out
            assert out[0] == pytest.approx(
                ptr[0] * records[i]["area_sqkm"] * 1e6 / 3600
            )
            assert out[0] > 0


@pytest.fixture
def initialized(example, tmp_path):
    _, model_config, records, times, forcing = example
    root = tmp_path / "ngen"
    bmi.write_realization(root, model_config, records, times, forcing)
    path = root / "bmi" / "cat-1.json"
    component = bmi.CatchmentBMI()
    component.initialize(path)
    return component, path


def test_lifecycle_and_indexed_access(initialized):
    m, config = initialized
    with pytest.raises(ValueError, match="precipitation"):
        m.update()
    assert m.get_current_time() == 0
    m.set_value_at_indices(bmi.PRECIPITATION, np.array([0], dtype=np.int32), [0.75])
    m.get_value_ptr(bmi.TEMPERATURE)[0] = 272
    out = np.zeros(1)
    assert m.get_value_at_indices(bmi.PRECIPITATION, out, [0]) is out
    out[0] = 999
    assert m.get_value_ptr(bmi.PRECIPITATION)[0] == 0.75
    for index in [[1], [-1], [0.0], [0, 0]]:
        with pytest.raises(IndexError):
            m.get_value_at_indices(bmi.DISCHARGE, out, index)
    with pytest.raises(ValueError):
        m.set_value(bmi.TEMPERATURE, [1, 2])
    with pytest.raises(ValueError, match="Masked"):
        m.set_value(bmi.PRECIPITATION, np.ma.masked_array([9.0], mask=True))
    assert m.get_value_ptr(bmi.PRECIPITATION)[0] == 0.75
    with pytest.raises(KeyError):
        m.set_value(bmi.DEPTH, [0])
    with pytest.raises(KeyError):
        m.get_var_units("bad")
    assert m.get_grid_size(0) == m.get_grid_rank(0) == m.get_grid_node_count(0) == 1
    assert m.get_grid_type(0) == "scalar"
    assert m.get_grid_shape(0, np.zeros(1, dtype=int))[0] == 1
    with pytest.raises(ValueError):
        m.get_grid_type(1)
    with pytest.raises(NotImplementedError):
        m.get_grid_x(0, out)
    m.update_until(3600)
    first = m.get_value_ptr(bmi.DEPTH)[0]
    for t in [0, 4000, 18000, np.nan]:
        with pytest.raises(ValueError):
            m.update_until(t)
        assert m.get_current_time() == 3600
    m.update_until(3600)
    m.update_until(14400)
    assert m.get_current_time() == 14400
    with pytest.raises(ValueError, match="end time"):
        m.update()
    m.finalize()
    m.finalize()
    with pytest.raises(RuntimeError):
        m.update()
    m.initialize(config)
    m.set_value(bmi.PRECIPITATION, [0.75])
    m.set_value(bmi.TEMPERATURE, [272])
    m.update()
    assert first == m.get_value_ptr(bmi.DEPTH)[0]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("area_sqkm", 0),
        ("elev_mean", float("nan")),
        ("slope_mean", -1),
        ("divide_id", "../cat-2"),
        ("divide_id", "cat-10"),
    ],
)
def test_reject_invalid_catchment_before_writing(example, tmp_path, key, value):
    _, model_config, records, times, forcing = example
    records[0][key] = value
    root = tmp_path / "ngen"
    with pytest.raises(ValueError):
        bmi.write_realization(root, model_config, records, times, forcing)
    assert not root.exists()


def test_reject_bad_forcing_and_duplicate_files(example, tmp_path):
    _, config, records, times, forcing = example
    root = tmp_path / "ngen"
    with pytest.raises(ValueError, match="hour"):
        bmi.write_realization(root, config, records, times[::2], forcing[:, ::2])
    with pytest.raises(ValueError, match="site"):
        bmi.write_realization(root, config, records, times, forcing[1:])
    for row in [[-1, 270], [np.nan, 270], [0, 0]]:
        invalid = forcing.copy()
        invalid[0, 1] = row
        with pytest.raises(ValueError, match="precipitation"):
            bmi.write_realization(root, config, records, times, invalid)
    for invalid in (
        forcing.astype(str),
        forcing.astype(bool),
        np.ma.masked_greater(forcing, 277),
    ):
        with pytest.raises(ValueError):
            bmi.write_realization(root, config, records, times, invalid)
    assert not root.exists()
    bmi.write_realization(root, config, records, times, forcing)
    with pytest.raises(FileExistsError):
        bmi.write_realization(root, config, records, times, forcing)


def test_realization_protects_output_and_validates_bundle(example, tmp_path):
    _, config, records, times, forcing = example
    root = tmp_path / "ngen"
    bogus = tmp_path / "incorrect.yml"
    bogus.write_text("model: wrong")
    with pytest.raises(ValueError, match="Unsupported"):
        bmi.write_realization(root, bogus, records, times, forcing)
    assert not root.exists()
    (root / "outputs").mkdir(parents=True)
    old = root / "outputs/cat-10.csv"
    old.write_text("previous experiment")
    with pytest.raises(FileExistsError):
        bmi.write_realization(root, config, records, times, forcing)
    assert old.read_text() == "previous experiment"
    assert not (root / "bmi").exists()
    assert not (root / "forcing").exists()


def test_realization_uses_utc_and_checks_hourly_alignment(example, tmp_path):
    _, config, records, times, forcing = example
    root = tmp_path / "ngen"
    times = pd.DatetimeIndex(
        times.to_numpy(dtype="datetime64[s]"), tz="UTC"
    ).tz_convert("America/Chicago")
    for wrong in [times + pd.Timedelta(minutes=1), times[::-1], times[:1]]:
        with pytest.raises(ValueError, match="hour"):
            bmi.write_realization(root, config, records, wrong, forcing)
    path = bmi.write_realization(root, config, records, times, forcing)
    assert json.loads(path.read_text())["time"]["start_time"] == "2020-02-29 21:00:00"


def test_realization_accepts_fall_back_clock_and_rejects_ambiguous_labels(
    example, tmp_path
):
    _, config, records, _, forcing = example
    root = tmp_path / "deployment"
    labels = [
        "2020-11-01T00:00:00-05:00",
        "2020-11-01T01:00:00-05:00",
        "2020-11-01T01:00:00-06:00",
        "2020-11-01T02:00:00-06:00",
    ]
    for invalid in [
        ["05:00", "06:00", "07:00", "08:00"],
        ["2020-11-01 06:00:00+00:60", *labels[1:]],
    ]:
        with pytest.raises(ValueError, match="hour"):
            bmi.write_realization(root, config, records, invalid, forcing)
        assert not root.exists()
    for index, times in enumerate(
        (labels, [pd.Timestamp(t).to_pydatetime() for t in labels])
    ):
        path = bmi.write_realization(root / str(index), config, records, times, forcing)
        assert json.loads(path.read_text())["time"] == {
            "start_time": "2020-11-01 05:00:00",
            "end_time": "2020-11-01 08:00:00",
            "output_interval": 3600,
        }


def _capture(driver):
    driver.set_value("ngen::serialization_create", np.array([1], dtype=np.int32))
    size = driver.get_value("ngen::serialization_size", np.zeros(1, dtype=np.int64))[0]
    assert size == driver.get_var_nbytes("ngen::serialization_state") > 0
    payload = driver.get_value(
        "ngen::serialization_state", np.empty(size, dtype=np.uint8)
    )
    driver.set_value("ngen::serialization_free", np.array([1], dtype=np.int32))
    assert driver.get_var_nbytes("ngen::serialization_state") == 0
    return payload


def test_relative_config_and_zero_hour_snapshot(example, tmp_path, monkeypatch):
    _, config, records, _, _ = example
    site = dict(records[0], train_cfg_file=str(config.relative_to(tmp_path)))
    path = tmp_path / "cat-1.json"
    driver = bmi.CatchmentBMI()
    monkeypatch.chdir(tmp_path.parent)
    for bad in ([str(config)], None, ""):
        path.write_text(json.dumps(dict(site, train_cfg_file=bad)))
        with pytest.raises(ValueError, match="train_cfg_file"):
            driver.initialize(path)
    for hours in (0, 2.5, False):
        path.write_text(json.dumps(dict(site, hours=hours)))
        with pytest.raises(ValueError, match="hours"):
            driver.initialize(path)
    path.write_text(json.dumps(site))
    driver.initialize(path)
    cold = _capture(driver)
    assert cold[:4].tobytes() == b"NGL1"
    driver.set_value(bmi.PRECIPITATION, [1])
    driver.set_value(bmi.TEMPERATURE, [276])
    driver.update()
    out = driver.get_value_ptr(bmi.DEPTH)
    driver.set_value("ngen::serialization_size", [len(cold)])
    driver.set_value("ngen::serialization_state", cold)
    assert out[0] == 0
    assert driver.get_current_time() == 0
    assert driver.get_end_time() == np.finfo(float).max
    with pytest.raises(ValueError, match="precipitation"):
        driver.update()
    assert np.array_equal(_capture(driver), cold)


def _next_config(config, hours):
    record = json.loads(config.read_text())
    start = pd.Timestamp(record["start_time"]) + pd.Timedelta(hours=hours)
    record["start_time"] = str(start)
    target = config.with_name(f"next-{hours}.json")
    target.write_text(json.dumps(record))
    return target


def _restore(driver, payload):
    driver.set_value("ngen::serialization_size", [len(payload)])
    driver.set_value("ngen::serialization_state", payload)


def test_native_protocol_contract_and_resume(initialized):
    a, config = initialized
    for name, dtype, units in [
        ("create", "int32", "ngen::trigger"),
        ("free", "int32", "ngen::trigger"),
        ("size", "int64", "bytes"),
        ("state", "uint8", "ngen::opaque"),
    ]:
        key = "ngen::serialization_" + name
        assert key not in a.get_input_var_names() + a.get_output_var_names()
        assert a.get_var_units(key) == units
        assert a.get_var_type(key) == dtype
        assert a.get_var_itemsize(key) == np.dtype(dtype).itemsize
    a.set_value(bmi.PRECIPITATION, [2.5])
    a.set_value(bmi.TEMPERATURE, [282])
    a.update_until(7200)
    payload = _capture(a)
    copy = bmi.CatchmentBMI()
    assert payload[:4].tobytes() == b"NGL2"
    copy.initialize(_next_config(config, 2))
    ptr = copy.get_value_ptr(bmi.DEPTH)
    copy.set_value("ngen::serialization_size", np.array([payload.size], dtype=np.int64))
    assert copy.get_var_nbytes("ngen::serialization_state") == payload.size
    copy.set_value("ngen::serialization_state", payload)
    assert copy.get_value_ptr(bmi.DEPTH) is ptr
    assert copy.get_current_time() == 7200 and copy.get_end_time() == 7200 + 4 * 3600
    assert np.array_equal(_capture(copy), payload)
    a.update()
    copy.update()
    assert np.array_equal(_capture(copy), _capture(a))
    # A second hot start must add only hours elapsed in the second job.
    third = bmi.CatchmentBMI()
    third.initialize(_next_config(config, 3))
    _restore(third, _capture(copy))
    third.update()
    a.update()
    assert np.array_equal(_capture(third), _capture(a))


def test_checkpoint_rejects_noncontiguous_generated_windows(initialized):
    driver, config = initialized
    driver.set_value(bmi.PRECIPITATION, [2.5])
    driver.set_value(bmi.TEMPERATURE, [282])
    driver.update_until(7200)
    payload = _capture(driver)
    for delta in [0, 1, 3, 26]:
        other = bmi.CatchmentBMI()
        other.initialize(_next_config(config, delta))
        with pytest.raises(ValueError, match="UTC hour"):
            _restore(other, payload)
        assert other.get_current_time() == 0
    for bad in ["2020-02-29 23:00:01", "2020-02-30 00:00:00", None]:
        data = json.loads(config.read_text())
        data["start_time"] = bad
        config.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="start_time"):
            other.initialize(config)


def test_live_bundle_replacement_does_not_silently_reuse_old_weights(initialized):
    active, config = initialized
    path = active._model.source_files[2]
    weights = torch.load(path, weights_only=True, map_location="cpu")
    weights["head.net.0.bias"] += 5
    torch.save(weights, path)
    with pytest.raises(ValueError, match="changed while in use"):
        bmi.CatchmentBMI().initialize(config)
    active.finalize()
    with pytest.raises(ValueError, match="differs.*realization"):
        bmi.CatchmentBMI().initialize(config)


def test_invalid_checkpoint_flux_and_unset_forcing(initialized):
    driver, config = initialized
    driver.set_value(bmi.PRECIPITATION, [1])
    driver.set_value(bmi.TEMPERATURE, [275])
    driver.update()
    raw = bytearray(_capture(driver)[:-32])
    struct.pack_into("<d", raw, bmi.restart._HEADER.size - 8, 100.0)
    bad = np.frombuffer(raw + hashlib.sha256(raw).digest(), dtype=np.uint8)
    other = bmi.CatchmentBMI()
    other.initialize(_next_config(config, 1))
    with pytest.raises(ValueError, match="checkpoint state"):
        _restore(other, bad)
    assert other.get_current_time() == 0
    driver.get_value_ptr(bmi.PRECIPITATION)[0] = np.nan
    with pytest.raises(ValueError, match="checkpoint forcing"):
        _capture(driver)


def test_restart_when_other_host_changes_torch_defaults(example, tmp_path):
    _, config, records, times, forcing = example
    root = tmp_path / "ngen"
    bmi.write_realization(root, config, records, times, forcing)
    a, b = bmi.CatchmentBMI(), bmi.CatchmentBMI()
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        config = root / "bmi/cat-1.json"
        a.initialize(config)
        b.initialize(_next_config(config, 1))
        a.set_value(bmi.PRECIPITATION, [1.0])
        a.set_value(bmi.TEMPERATURE, [280.0])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a.update()
            payload = _capture(a)
        _restore(b, payload)
        a.update()
        b.update()
        assert np.array_equal(_capture(a), _capture(b))
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(original)


def test_bad_checkpoint_does_not_mutate_model(initialized, tmp_path):
    driver, config = initialized
    driver.set_value(bmi.PRECIPITATION, [1])
    driver.set_value(bmi.TEMPERATURE, [275])
    driver.update()
    payload = _capture(driver)
    with pytest.raises(ValueError, match="byte"):
        driver.set_value("ngen::serialization_size", np.array([2**40]))
    driver.set_value("ngen::serialization_size", np.array([payload.size]))
    key = "ngen::serialization_state"
    with pytest.raises(ValueError, match="size"):
        driver.set_value(key, payload[:-1])
    with pytest.raises(ValueError, match="checksum"):
        driver.set_value(key, payload ^ 1)
    assert np.array_equal(_capture(driver), payload)
    other = bmi.CatchmentBMI()
    other.initialize(_next_config(config.with_name("cat-10.json"), 1))
    other.set_value("ngen::serialization_size", np.array([payload.size]))
    with pytest.raises(ValueError, match="Incompatible"):
        other.set_value(key, payload)
    record = json.loads(config.read_text())
    record["train_cfg_file"] = str(
        OWPLSTM([1, 273, 100, 3], [2, 4, 30, 2], 1, 0.1, hidden_size=4).export_owp(
            tmp_path / "second"
        )
    )
    config.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="differs from"):
        other.initialize(config)
    del record["model_sha256"]
    config.write_text(json.dumps(record))
    other.initialize(_next_config(config, 1))
    other.set_value("ngen::serialization_size", np.array([payload.size]))
    with pytest.raises(ValueError, match="Incompatible"):
        other.set_value(key, payload)
    assert other.get_current_time() == 0


@pytest.mark.skipif(
    not os.getenv("NGEN_EXE"),
    reason="Set NGEN_EXE to the Python-enabled NextGen executable",
)
def test_native_checkpoint_continuation(tmp_path, example):
    """Launch separate native processes and compare to a continuous model."""
    _, model_config, records, times, forcing = example
    cat = {
        "id": "cat-1",
        "type": "Feature",
        "properties": {"areasqkm": 12.0, "toid": "nex-1"},
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [[[[1, 0], [1, 1], [2, 1], [1, 0]]]],
        },
    }
    nex = {
        "id": "nex-1",
        "type": "Feature",
        "properties": {"toid": "cat-2"},
        "geometry": {"type": "Point", "coordinates": [1, 0]},
    }
    for name, feature in [("cat", cat), ("nex", nex)]:
        (tmp_path / f"{name}.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": [feature]})
        )
    checkpoint = tmp_path / "warm.ckpt"

    def run(name, sl, protocol=None, *, expect_failure=False):
        path = bmi.write_realization(
            tmp_path / name, model_config, records[:1], times[sl], forcing[:1, sl]
        )
        if protocol:
            doc = json.loads(path.read_text())
            doc["serialization"] = {"path": str(checkpoint), **protocol}
            path.write_text(json.dumps(doc))
        result = subprocess.run(
            [
                str(Path(os.environ["NGEN_EXE"]).resolve()),
                "cat.geojson",
                "all",
                "nex.geojson",
                "all",
                str(path),
            ],
            cwd=tmp_path,
            timeout=90,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if expect_failure:
            assert result.returncode != 0, result.stdout
            assert "next UTC hour" in result.stdout, result.stdout
            return None
        assert result.returncode == 0, result.stdout
        assert "Unit conversion failure" not in result.stdout
        return pd.read_csv(path.parent / "outputs/cat-1.csv")[
            ["Time", bmi.DEPTH, bmi.DISCHARGE]
        ]

    uninterrupted = run("continuous", slice(None))
    first = run("first", slice(0, 2), {"save": {"frequency": -1, "fatal": True}})
    assert checkpoint.stat().st_size > 0
    second = run(
        "second", slice(2, None), {"restore": {"step": "latest", "fatal": True}}
    )
    pd.testing.assert_frame_equal(
        uninterrupted, pd.concat([first, second], ignore_index=True), check_exact=True
    )
    run(
        "overlap",
        slice(1, 3),
        {"restore": {"step": "latest", "fatal": True}},
        expect_failure=True,
    )


@pytest.mark.parametrize("existing", [False, True])
def test_failed_realization_leaves_no_manifest_and_can_retry(
    example, tmp_path, monkeypatch, existing
):
    _, cfg, sites, times, x = example
    root = tmp_path / "deployment"
    if existing:
        root.mkdir()
        (root / "divides.geojson").write_text("existing fabric")
        (root / "outputs").mkdir()
    original = pd.DataFrame.to_csv

    def broken(self, path, *args, **kwargs):
        if path.name == "cat-10.csv":
            raise OSError("No space for forcing")
        return original(self, path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_csv", broken)
        with pytest.raises(OSError, match="space"):
            bmi.write_realization(root, cfg, sites, times, x)
    if existing:
        assert {p.name for p in root.iterdir()} == {"divides.geojson", "outputs"}
    else:
        assert not root.exists()
    manifest = bmi.write_realization(root, cfg, sites, times, x)
    config = json.loads(manifest.read_text())
    assert config["global"]["forcing"]["path"] == str(root / "forcing")
    assert config["output"]["root"] == str(root / "outputs")
    if existing:
        assert (root / "divides.geojson").read_text() == "existing fabric"
