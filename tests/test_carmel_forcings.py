"""Offline checks for the optional NGIAB preparation environment."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuralngen.distributed.forcings import align_aorc, load_forcings

pytest.importorskip("netCDF4")


@pytest.fixture
def adapter(monkeypatch):
    pytest.importorskip("data_processing.subset")
    pytest.importorskip("data_processing.forcings")
    pytest.importorskip("zarr")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_carmel

    return prepare_carmel


def _grid(adapter):
    from shapely.geometry import box

    frame = adapter.gpd.GeoDataFrame(
        {"divide_id": ["south", "north"]},
        geometry=[box(0, 0, 1.5, 1), box(1, 1, 2, 2)],
        crs=4326,
    )
    dims = ("time", "y", "x")
    dates = pd.date_range("2020-02-29 22:00", periods=3, freq="h")
    values = np.arange(12, dtype=float).reshape(3, 2, 2)
    data = adapter.xr.Dataset(
        {
            "APCP_surface": (dims, values, {"units": "kg/m^2"}),
            "TMP_2maboveground": (dims, values + 280, {"units": "K"}),
        },
        coords={"x": [0.5, 1.5], "y": [1.5, 0.5], "time": dates},
    )
    return data, frame


def test_ngiab_weights_orientation_and_utc_intervals(adapter, tmp_path):
    data, frame = _grid(adapter)
    raw = adapter.zonal(data, frame)
    raw.to_netcdf(tmp_path / "raw.nc", engine="netcdf4")
    ids = ["north", "south"]
    path = align_aorc(tmp_path / "raw.nc", ids, tmp_path / "out.nc")
    clock, values = load_forcings(path, ids)
    assert clock.equals(data.indexes["time"][:-1])
    # One full northern cell and a 2:1 mixture of the two southern cells.
    np.testing.assert_allclose(values[0], [[5, 281], [9, 285]])
    np.testing.assert_allclose(
        values[1], [[6 + 1 / 3, 282 + 1 / 3], [10 + 1 / 3, 286 + 1 / 3]]
    )


def test_ngiab_refuses_gaps_flipped_rows_and_incomplete_coverage(adapter):
    data, frame = _grid(adapter)
    with pytest.raises(ValueError, match="north to south"):
        adapter.zonal(data.isel(y=[1, 0]), frame)
    with pytest.raises(ValueError, match="coverage"):
        adapter.zonal(data, frame.set_geometry(frame.geometry.translate(xoff=0.2)))
    data["APCP_surface"].values[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="Missing AORC"):
        adapter.zonal(data, frame)


def test_annual_cutout_fetches_every_required_chunk(adapter, monkeypatch, tmp_path):
    # Cover a chunk boundary on all axes and include the final precipitation endpoint.
    days = pd.date_range("2021-01-01", periods=8760, freq="h")
    monkeypatch.setattr(adapter, "START", days[71])
    monkeypatch.setattr(adapter, "STOP", days[72])
    arr = np.arange(len(days) * 16, dtype=float).reshape(len(days), 4, 4)
    grid = np.arange(4) / 120
    dims = ("time", "latitude", "longitude")
    ds = adapter.xr.Dataset(
        {k: (dims, arr, {"units": u}) for k, u in zip(adapter.FIELDS, ["kg/m^2", "K"])},
        coords={"latitude": grid, "longitude": grid, "time": days},
    )
    ds.to_zarr(
        tmp_path / "2021.zarr",
        consolidated=True,
        encoding={k: {"chunks": (72, 2, 2)} for k in adapter.FIELDS},
    )
    seen = set()

    def verify(root, year, key):
        assert (root / f"{year}.zarr" / key).is_file()
        seen.add(key)

    monkeypatch.setattr(adapter, "fetch", verify)
    with ThreadPoolExecutor(2) as pool:
        data = adapter.cutout(tmp_path, 2021, (0.01, 0.01, 0.013, 0.013), pool)
    assert data.indexes["time"].equals(days[71:73])
    np.testing.assert_array_equal(data.APCP_surface.values, arr[71:73, 2:0:-1, 1:3])
    assert {k for k in seen if "/" in k and k.split("/")[0] in adapter.FIELDS} == {
        f"{name}/{i}.{j}.{k}"
        for name in adapter.FIELDS
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
    }
