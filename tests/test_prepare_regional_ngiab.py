"""Exercise the regional collection and publication gates without network access."""

import hashlib
import json
import sqlite3
import sys
from collections import namedtuple
from contextlib import closing
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TRAIN, RESERVE = "01012345", "02012345"
HAS_GEO = find_spec("geopandas") is not None


@pytest.fixture
def adapter(monkeypatch):
    # Leave optional imports intact in the preparation environment. Keep
    # offline validation and publication tests runnable in CPU-only CI.
    monkeypatch.syspath_prepend(str(SCRIPTS))
    if not HAS_GEO:
        monkeypatch.setitem(sys.modules, "geopandas", SimpleNamespace())
        monkeypatch.setitem(
            sys.modules,
            "check_coastal_geometry",
            SimpleNamespace(AREA_TOL_M2=0.001, check_case=None),
        )
    if not HAS_GEO or find_spec("data_processing") is None or find_spec("zarr") is None:
        monkeypatch.setitem(
            sys.modules,
            "prepare_carmel",
            SimpleNamespace(
                START=pd.Timestamp("2018-09-01"),
                STOP=pd.Timestamp("2024-06-01"),
                Basin=namedtuple("Basin", "name outlet divides area_km2"),
                prepare=None,
            ),
        )
    spec = spec_from_file_location(
        "regional_test", SCRIPTS / "prepare_regional_ngiab.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module.carmel_observations, "_download", lambda url: pytest.fail(url)
    )
    monkeypatch.setattr(
        module, "prepare", lambda *a, **kw: pytest.fail("Unexpected NOAA request")
    )
    return module


@pytest.fixture
def registry():
    return pd.DataFrame(
        {
            "gauge": [TRAIN, RESERVE],
            "huc_02": ["01", "02"],
            "role": ["train", "reserve"],
            "regime": ["snow", "dry"],
            "latitude": [44, 40],
            "longitude": [-70, -75],
            "usgs_mi2": [10, 20],
            "area_km2": [26, 52],
            "divides": [1, 2],
            "outlet": ["wb-1", "nex-2"],
        }
    ).set_index("gauge")


@pytest.mark.skipif(
    not HAS_GEO, reason="GeoPandas projects registered gauge coordinates"
)
def test_registry_preserves_codes_and_projects_points(adapter, registry, tmp_path):
    path = tmp_path / "stations.csv"
    registry.to_csv(path)
    sites = adapter.stations(path)
    assert list(sites.index) == [TRAIN, RESERVE]
    assert list(sites.huc_02) == ["01", "02"]
    assert sites.crs.to_epsg() == 5070 and not sites.supplemental.any()


@pytest.mark.parametrize(
    "field,value",
    [
        ("gauge", TRAIN),
        ("gauge", "123"),
        ("gauge", ""),
        ("role", "test"),
        ("usgs_mi2", 0),
        ("area_km2", 60),
    ],
)
def test_registry_rejects_invalid_sites(adapter, registry, tmp_path, field, value):
    rows = registry.reset_index()
    rows.at[1, field] = value
    path = tmp_path / "invalid.csv"
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError):
        adapter.stations(path)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "coverage",
        "constant",
        "infinite",
        "negative",
        "wrong_hour",
        "wrong_site",
        "digest",
        "output_units",
        "parameter_code",
        "start_utc",
        "stop_exclusive_utc",
        "outlet",
    ],
)
def test_cached_observations(adapter, registry, tmp_path, monkeypatch, fault):
    # Three five-hour periods allow the 80% threshold to be tested exactly.
    monkeypatch.setattr(adapter, "STOP", adapter.START + pd.Timedelta(hours=16))
    monkeypatch.setattr(adapter, "PERIODS", (slice(1, 6), slice(6, 11), slice(11, 16)))
    site = registry.loc[TRAIN]
    hours = pd.date_range(adapter.START, periods=16, freq="h", tz="UTC")
    flow = ["", *([1, 2, 3, 4, ""] * 3)]
    if fault == "coverage":
        flow[8] = ""
    if fault == "infinite":
        flow[2] = float("inf")
    if fault == "negative":
        flow[2] = -1
    if fault == "constant":
        flow[11:15] = [4] * 4
    df = pd.DataFrame(
        {"time": hours, "location_id": site.outlet, "discharge_m3s": flow}
    )
    if fault == "wrong_hour":
        df.loc[1, "time"] = hours[0]
    if fault == "outlet":
        df.loc[2, "location_id"] = "wb-42"
    csv = tmp_path / "observations.csv"
    info = tmp_path / "observations.json"
    df.to_csv(csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    report = {
        "gauges": {
            RESERVE if fault == "wrong_site" else TRAIN: {"location_id": site.outlet}
        },
        "start_utc": str(adapter.START.date()),
        "stop_exclusive_utc": str(adapter.STOP.date()),
        "parameter_code": "00060",
        "output_units": "m^3/s",
        "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
    }
    if fault in report:
        report[fault] = "wrong"
    info.write_text(json.dumps(report))
    if fault == "digest":
        csv.write_bytes(csv.read_bytes() + b"\n")
    if fault is None:
        assert adapter.observations(tmp_path, site, fetch=True) == (csv, info)
    else:
        with pytest.raises(ValueError):
            adapter.observations(tmp_path, site, fetch=True)


@pytest.mark.parametrize("fault", ["weather", "geometry"])
def test_staged_weather_reused_before_publication(
    adapter, registry, tmp_path, monkeypatch, fault
):
    root = tmp_path / "regional" / TRAIN
    source = root / "observations.csv"
    site = registry.loc[TRAIN]

    def prepare(fabric, stage, *, basin, weather_cache):
        assert fabric == tmp_path / "hydrofabric/conus_nextgen.gpkg"
        assert basin.name == TRAIN and basin.outlet == site.outlet
        assert weather_cache == root.parent / "aorc"
        assert not source.exists()
        case = stage / "inputs/case.json"
        case.parent.mkdir(parents=True)
        case.write_text("{}")
        return case

    def check(case, station):
        assert (case.parent.parent / source.name).resolve() == source
        assert not (root / "inputs").exists()
        if fault == "geometry":
            raise ValueError("bad geometry")
        return {"divides": 1}, set(), None

    download = Mock(side_effect=prepare)
    monkeypatch.setattr(adapter, "prepare", download)
    validate = Mock(
        side_effect=ValueError("bad weather") if fault == "weather" else None
    )
    monkeypatch.setattr(adapter, "validate_inputs", validate)
    monkeypatch.setattr(adapter, "check_case", check)
    staged = adapter.stage_weather(tmp_path, site)
    assert staged.is_file() and not (root / "inputs").exists()
    assert adapter.stage_weather(tmp_path, site) == staged
    source.write_text("cached")
    link = staged.parent.parent / source.name
    with pytest.raises(ValueError, match=f"bad {fault}"):
        adapter.collect(tmp_path, site, [source])
    assert staged.is_file() and not (root / "inputs").exists()
    assert not link.is_symlink() and source.read_text() == "cached"
    # A crashed process could have left a matching link in the staging area.
    link.symlink_to(source)
    validate.side_effect = None
    fault = None
    assert adapter.collect(tmp_path, site, [source]) == {"divides": 1}
    assert (root / "inputs/case.json").is_file() and not staged.parent.parent.exists()
    with pytest.raises(FileExistsError):
        adapter.collect(tmp_path, site, [source])
    assert source.read_text() == "cached"
    download.assert_called_once()
    assert validate.call_count == 2


def test_retry_requests_only_incomplete_station(
    adapter, registry, tmp_path, monkeypatch
):
    case = tmp_path / "regional" / TRAIN / "inputs/case.json"
    case.parent.mkdir(parents=True)
    case.write_text("{}")
    fetch = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(adapter, "observations", fetch)
    with pytest.raises(RuntimeError, match=RESERVE):
        adapter.fetch_cases(tmp_path, registry)
    fetch.assert_called_once()
    assert fetch.call_args.args[0] == tmp_path / "regional" / RESERVE
    assert fetch.call_args.kwargs == {"fetch": True}
    assert case.read_text() == "{}"


@pytest.mark.parametrize("fault", [None, "missing", "previous", "shared", "overlap"])
def test_verify_requires_complete_and_disjoint_cases(
    adapter, registry, tmp_path, monkeypatch, fault
):
    previous = tmp_path / "owp_snow/09000000/network.sqlite"
    previous.parent.mkdir(parents=True)
    with closing(sqlite3.connect(previous)) as db, db:
        db.execute("CREATE TABLE flowpaths (divide_id,id,toid)")
        db.execute("INSERT INTO flowpaths VALUES ('cat-0','wb-0','nex-0')")
    folder = tmp_path / "regional"
    for gauge in registry.index:
        path = folder / gauge / "inputs/case.json"
        path.parent.mkdir(parents=True)
        if fault != "missing" or gauge != RESERVE:
            path.write_text("{}")

    def check(case, site):
        case.read_text()
        ids = {
            TRAIN: "cat-1",
            RESERVE: {"previous": "nex-0", "shared": "cat-1"}.get(fault, "cat-2"),
        }
        geom = Mock()
        geom.intersects.return_value = True
        geom.intersection.return_value.area = 1 if fault == "overlap" else 0
        return {"gauge": site.name, "divides": site.divides}, {ids[site.name]}, geom

    monkeypatch.setattr(adapter, "observations", lambda *args: None)
    monkeypatch.setattr(adapter, "validate_inputs", lambda *args: None)
    monkeypatch.setattr(adapter, "check_case", check)
    manifest = folder / "manifest.json"
    inventory = folder / "inventory.csv"
    if fault:
        for file in (manifest, inventory):
            file.write_text("prior")
        with pytest.raises(FileNotFoundError if fault == "missing" else ValueError):
            adapter.verify(tmp_path, registry)
        assert manifest.read_text() == inventory.read_text() == "prior"
    else:
        adapter.verify(tmp_path, registry)
        assert json.loads(manifest.read_text()) == {
            site.role: {gauge: str(folder / gauge / "inputs/case.json")}
            for gauge, site in registry.iterrows()
        }
        assert list(pd.read_csv(inventory).role) == ["train", "reserve"]


@pytest.mark.parametrize(
    "fault",
    ["test_start", "observations", "Time", "ids", "APCP_surface", "TMP_2maboveground"],
)
def test_verify_hour_ending_archive_and_case(
    adapter, registry, tmp_path, monkeypatch, fault
):
    from neuralngen.distributed.forcings import align_aorc

    nc = pytest.importorskip("netCDF4")
    site = registry.loc[TRAIN]
    monkeypatch.setattr(adapter, "STOP", adapter.START + pd.Timedelta(hours=3))
    cfg = {
        "fabric": f"{TRAIN}.gpkg",
        "outlet": site.outlet,
        "mapping": adapter.NGIAB_V22,
        "forcings": "forcings.nc",
        "observations": "../observations.csv",
        "train_start": "2018-10-01",
        "validation_start": "2022-10-01",
        "test_start": "2023-10-01",
    }
    case = tmp_path / "case.json"
    case.write_text(json.dumps(cfg))
    source = tmp_path / "aorc_hour_ending.nc"
    with nc.Dataset(source, "w") as ds:
        ds.createDimension("catchment-id", 1)
        ds.createDimension("time", 4)
        ds.createVariable("ids", str, ("catchment-id",))[0] = "cat-1"
        clock = ds.createVariable("Time", "i8", ("time",))
        clock.units = "seconds since 1970-01-01 00:00:00"
        clock[:] = [adapter.START.value // 10**9 + 3600 * i for i in range(4)]
        dims = ("catchment-id", "time")
        ds.createVariable("APCP_surface", "f8", dims)[0, :] = [0, 1, 2, 3]
        ds.createVariable("TMP_2maboveground", "f8", dims)[0, :] = [275, 276, 277, 278]
    aligned = align_aorc(source, ["cat-1"], tmp_path / "forcings.nc")
    adapter.validate_inputs(case, site)
    if fault in cfg:
        cfg[fault] = "2023-09-30" if fault == "test_start" else "other.csv"
        case.write_text(json.dumps(cfg))
    else:
        with nc.Dataset(aligned, "r+") as ds:
            if fault == "ids":
                ds["ids"][0] = "cat-2"
            elif fault == "Time":
                ds["Time"][1] += 3600
            else:
                # Deliberately use precipitation at t or temperature at t+1.
                ds[fault][0, 0] = 0 if fault == "APCP_surface" else 276
    with pytest.raises(ValueError):
        adapter.validate_inputs(case, site)
