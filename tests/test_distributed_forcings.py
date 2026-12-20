"""NGIAB and legacy ngen NetCDF adapter tests without external files."""

import numpy as np
import pandas as pd
import pytest

from neuralngen.distributed.forcings import align_aorc, load_forcings, reference_clock

nc = pytest.importorskip("netCDF4")


def _fixture(tmp_path, *, legacy=False):
    path = tmp_path / "forcings.nc"
    with nc.Dataset(path, "w") as ds:
        dim = "catchment-id"
        ds.createDimension(dim, 3)
        ds.createDimension("time", 4)
        ids = ds.createVariable("ids", str, (dim,))
        ids[:] = np.array(["cat-3", "cat-1", "cat-2"], dtype=object)
        times = np.arange(4) * 3600 + 1569888000
        if legacy:
            t = ds.createVariable("Time", "f8", ("time",))
            t.units = "ns"
            t[:] = times * 1e9
        else:
            t = ds.createVariable("Time", "i4", (dim, "time"))
            t.units = "s"
            t.epoch_start = "01/01/1970 00:00:00"
            t[:] = np.tile(times, (3, 1))
        amount = np.arange(12, dtype=np.float64).reshape(3, 4)
        if not legacy:
            apcp = ds.createVariable("APCP_surface", "f4", (dim, "time"))
            apcp.units = "kg m^-2"
            apcp[:] = amount
        rate = ds.createVariable("precip_rate", "f8", ("time", dim))
        rate.units = "mm s^-1"
        rate[:] = amount.T / 3600
        temp = ds.createVariable(
            "TMP_2maboveground", "i2", (dim, "time"), fill_value=-9999
        )
        temp.units = "K"
        temp.scale_factor = 0.5
        temp.add_offset = 260.0
        temp[:] = amount + 270.0
    return path


@pytest.mark.parametrize("legacy", [True, False])
def test_time_units_physical_quantities_and_id_order(tmp_path, legacy):
    p = _fixture(tmp_path, legacy=legacy)
    dates, x = load_forcings(p, ["cat-2", "cat-3"])
    assert dates.equals(pd.date_range("2019-10-01", periods=4, freq="h"))
    assert reference_clock(p, "cat-2").equals(dates)
    assert x.dtype == np.float64
    assert x.shape == (2, 4, 2)
    np.testing.assert_allclose(x[..., 0], [[8, 9, 10, 11], [0, 1, 2, 3]])
    np.testing.assert_allclose(x[..., 1], [[278, 279, 280, 281], [270, 271, 272, 273]])
    _, only = load_forcings(p, ["cat-2"])
    np.testing.assert_allclose(only, x[:1])


def test_forecast_has_no_fallback_over_data_gaps(tmp_path):
    p = _fixture(tmp_path)
    with nc.Dataset(p, "r+") as ds:
        ds["APCP_surface"][1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        load_forcings(p, ["cat-1"])
    # Unrequested divides may have their own gaps.
    _, x = load_forcings(p, ["cat-2"])
    assert x[0, 0, 0] == 8


@pytest.mark.parametrize(
    ("field", "idx", "value", "error"),
    [
        ("Time", (0, 1), 1569888000, "contiguous hourly"),
        ("Time", (1, 1), 1569888000, "Mismatched Time"),
        ("TMP_2maboveground", (0, 0), np.ma.masked, "Missing or nonfinite"),
        ("TMP_2maboveground", (0, 0), -2.0, "positive Kelvin"),
        ("APCP_surface", (0, 2), -2.0, "nonnegative"),
        ("ids", 2, "cat-3", "unique"),
    ],
)
def test_invalid_forcings(tmp_path, field, idx, value, error):
    path = _fixture(tmp_path)
    with nc.Dataset(path, "r+") as ds:
        ds[field][idx] = value
    with pytest.raises(ValueError, match=error):
        load_forcings(path, ["cat-3", "cat-1"])


@pytest.mark.parametrize(
    ("var", "unit"),
    [
        ("APCP_surface", "mm/s"),
        ("TMP_2maboveground", "C"),
        ("Time", "weeks"),
    ],
)
def test_mismatched_units(tmp_path, var, unit):
    path = _fixture(tmp_path)
    with nc.Dataset(path, "r+") as ds:
        ds[var].units = unit
    with pytest.raises(ValueError, match="units"):
        load_forcings(path, ["cat-2"])


def test_matching_cf_origin_and_missing_ids(tmp_path):
    path = _fixture(tmp_path)
    with nc.Dataset(path, "r+") as ds:
        ds["Time"].units = "hours since 2019-10-01T00:00:00Z"
        ds["Time"][:] = np.tile(np.arange(4), (3, 1))
    dates, _ = load_forcings(path, ["cat-1"])
    assert dates.equals(pd.date_range("2019-10-01", periods=4, freq="h"))
    with pytest.raises(ValueError, match="cat-99"):
        load_forcings(path, ["cat-99"])
    with pytest.raises(ValueError, match="unique"):
        load_forcings(path, ["cat-1", "cat-1"])


def test_chunk_order_and_time_checks(tmp_path):
    path = tmp_path / "regional.nc"
    names = [f"cat-{i}" for i in range(65)]
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("catchment-id", len(names))
        ds.createDimension("time", 3)
        ids = ds.createVariable("ids", str, ("catchment-id",))
        ids[:] = np.array(names, dtype=object)
        dims = ("catchment-id", "time")
        t = ds.createVariable("Time", "i4", dims)
        t.units = "s"
        t[:] = np.tile([0, 3600, 7200], (len(names), 1))
        temp = ds.createVariable("TMP_2maboveground", "f4", dims)
        temp[:] = 273.15
        amount = ds.createVariable("APCP_surface", "f4", dims)
        amount.units = "mm h^-1"
        amount[:] = np.arange(3 * len(names)).reshape(len(names), 3)
        rate = ds.createVariable("precip_rate", "f4", dims)
        rate[:] = 0
    _, values = load_forcings(path, names[::-1])
    np.testing.assert_array_equal(values[:, 0, 0], np.arange(192, -1, -3))
    aligned = align_aorc(path, names[::-1], tmp_path / "aligned.nc")
    _, weather = load_forcings(aligned, names[::-1])
    np.testing.assert_array_equal(weather[:, :, 0], values[:, 1:, 0])
    with nc.Dataset(path, "r+") as ds:
        ds["Time"][0, :] = [3600, 7200, 10800]
    with pytest.raises(ValueError, match="Mismatched Time"):
        load_forcings(path, names[::-1])
    target = tmp_path / "failed.nc"
    with pytest.raises(ValueError, match="Mismatched Time"):
        align_aorc(path, names[::-1], target)
    assert not target.exists()


def test_align_verified_hour_ending_accumulations_once(tmp_path):
    source = _fixture(tmp_path)
    names = ["cat-1", "cat-3"]
    dates, before = load_forcings(source, names)
    target = align_aorc(source, names, tmp_path / "aligned.nc")
    after_dates, after = load_forcings(target, names)
    assert (after_dates == dates[:-1]).all()
    np.testing.assert_array_equal(after[:, :, 0], before[:, 1:, 0])
    np.testing.assert_array_equal(after[:, :, 1], before[:, :-1, 1])
    assert after[0, 0].tolist() == [5.0, 274.0]
    with pytest.raises(ValueError, match="already declares"):
        align_aorc(target, names, tmp_path / "twice.nc")
    with pytest.raises(FileExistsError):
        align_aorc(source, names, target)
    with pytest.raises(ValueError, match="Missing forcing"):
        align_aorc(source, names + ["cat-999"], tmp_path / "failed.nc")
    assert not (tmp_path / "failed.nc").exists()


def test_alignment_rejects_unverified_rate_only_input(tmp_path):
    with pytest.raises(ValueError, match="APCP_surface"):
        align_aorc(_fixture(tmp_path, legacy=True), ["cat-1"], tmp_path / "bad.nc")


@pytest.mark.parametrize(
    "origin,first",
    [
        ("01/01/70 00:00:00", "1970-01-01"),
        ("1/1/69", "1969-01-01"),
        ("1/1/68", "2068-01-01"),
        ("2019-10-01T05:30:00+05:30", "2019-10-01"),
    ],
)
def test_epoch_matches_ngen_two_digit_years_and_utc_offsets(tmp_path, origin, first):
    source = _fixture(tmp_path)
    with nc.Dataset(source, "r+") as ds:
        ds["Time"].epoch_start = origin
        ds["Time"][:] = np.arange(4) * 3600
    expected = pd.date_range(first, periods=4, freq="h")
    assert reference_clock(source, "cat-3").equals(expected)
    assert load_forcings(source, ["cat-3"])[0].equals(expected)


@pytest.mark.parametrize(
    "origin", ["10/01/19 00:00:00 CST", "2019-10-01T00:00:00.000000000001Z"]
)
def test_ambiguous_or_fractional_epoch_rejected(tmp_path, origin):
    source = _fixture(tmp_path)
    with nc.Dataset(source, "r+") as ds:
        ds["Time"].epoch_start = origin
    with pytest.raises(ValueError, match="epoch"):
        reference_clock(source, "cat-3")


def test_nanosecond_clock_remains_integer_with_identity_packing(tmp_path):
    source = _fixture(tmp_path)
    ticks = (np.arange(4) * 3600 + 1569888000) * np.int64(10**9)
    with nc.Dataset(source, "r+") as ds:
        ds.renameVariable("Time", "previous_time")
        axis = ds.createVariable("Time", "i8", ("time",))
        axis.units = "ns"
        axis[:] = ticks
        # A default netCDF4 read would cast ticks to float64 here.
        axis.scale_factor = 1.0
        axis.add_offset = 0.0
    times = reference_clock(source, "cat-3")
    assert times.equals(pd.date_range("2019-10-01", periods=4, freq="h"))
    with nc.Dataset(source, "r+") as ds:
        axis = ds["Time"]
        axis.set_auto_scale(False)
        axis[1] = ticks[1] + 1
    with pytest.raises(ValueError, match="contiguous hourly"):
        load_forcings(source, ["cat-3"])


def test_packed_temperature_cannot_wrap_to_positive_kelvin(tmp_path):
    p = _fixture(tmp_path)
    with nc.Dataset(p, "r+") as ds:
        field = ds["TMP_2maboveground"]
        field.set_auto_scale(False)
        field[0, 0] = np.int16(-653)
        # int16 multiplication would silently turn -65300 into 236 K.
        field.scale_factor = np.int16(100)
        field.add_offset = np.int16(0)
    with pytest.raises(ValueError, match="positive Kelvin"):
        load_forcings(p, ["cat-3"])


@pytest.mark.parametrize("unsigned", [False, True])
def test_packed_weather_uses_double_precision_and_packed_valid_range(
    tmp_path, unsigned
):
    p = _fixture(tmp_path)
    maximum = 50000 if unsigned else 12000
    raw = np.asarray(maximum, dtype="u2").view("i2")
    scale = np.float32(0.001)
    with nc.Dataset(p, "r+") as ds:
        field = ds["TMP_2maboveground"]
        field.set_auto_scale(False)
        if unsigned:
            field._Unsigned = "true"
        field[0, 0] = raw
        field.valid_range = np.array([0, raw], dtype=np.int16)
        field.scale_factor = scale
        field.add_offset = np.float32(250.0)
    _, values = load_forcings(p, ["cat-3"])
    assert values[0, 0, 1] == maximum * float(scale) + 250.0
    with nc.Dataset(p, "r+") as ds:
        field = ds["TMP_2maboveground"]
        field.set_auto_scale(False)
        field[0, 0] = raw + 1
    with pytest.raises(ValueError, match="Missing or nonfinite"):
        load_forcings(p, ["cat-3"])


def test_alignment_validates_only_retained_weather(tmp_path):
    source = _fixture(tmp_path)
    ids = ["cat-3"]
    _, before = load_forcings(source, ids)
    with nc.Dataset(source, "r+") as ds:
        ds["APCP_surface"][0, 0] = np.nan
        ds["TMP_2maboveground"][0, -1] = np.ma.masked
    with pytest.raises(ValueError, match="nonfinite"):
        load_forcings(source, ids)
    target = align_aorc(source, ids, tmp_path / "aligned.nc")
    _, after = load_forcings(target, ids)
    np.testing.assert_array_equal(after[:, :, 0], before[:, 1:, 0])
    np.testing.assert_array_equal(after[:, :, 1], before[:, :-1, 1])
    with nc.Dataset(source, "r+") as ds:
        ds["TMP_2maboveground"][0, -2] = np.ma.masked
    failed = tmp_path / "failed.nc"
    with pytest.raises(ValueError, match="nonfinite"):
        align_aorc(source, ids, failed)
    assert not failed.exists()


def test_packed_hour_numbers_with_integer_nanosecond_offset(tmp_path):
    source = _fixture(tmp_path)
    origin = np.int64(1569888000) * np.int64(10**9)
    with nc.Dataset(source, "r+") as ds:
        axis = ds["Time"]
        axis.units = "ns"
        axis[:] = np.arange(4)
        axis.scale_factor = np.int64(3600 * 10**9)
        axis.add_offset = origin
    assert reference_clock(source, "cat-2").equals(
        pd.date_range("2019-10-01", periods=4, freq="h")
    )
    with nc.Dataset(source, "r+") as ds:
        ds["Time"].add_offset = origin + 1
    with pytest.raises(ValueError, match="contiguous hourly"):
        load_forcings(source, ["cat-2"])
    with nc.Dataset(source, "r+") as ds:
        ds["Time"].add_offset = np.int64(2**63 - 1)
    with pytest.raises(ValueError, match="outside int64"):
        load_forcings(source, ["cat-2"])


def test_unsigned_clock_cannot_wrap_before_epoch(tmp_path):
    source = _fixture(tmp_path)
    with nc.Dataset(source, "r+") as ds:
        ds.renameVariable("Time", "previous_time")
        axis = ds.createVariable("Time", "u8", ("time",))
        axis.units = "s"
        axis[:] = np.array([2**64 - 3600, 0, 3600, 7200], dtype=np.uint64)
    with pytest.raises(ValueError, match="outside int64"):
        reference_clock(source, "cat-1")
