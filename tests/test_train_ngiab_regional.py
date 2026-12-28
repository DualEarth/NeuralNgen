"""Offline NGIAB workflow, from local NetCDF to a frozen spatial evaluation."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training, travel
from neuralngen.distributed.attributes import NGIAB_V22
from neuralngen.distributed.fabric import write_example_gpkg

nc = pytest.importorskip("netCDF4")


def _case(root, number, times):
    gauge = f"0100000{number}"
    folder = root / gauge / "inputs"
    folder.mkdir(parents=True)
    outlet = f"wb-{number}3"
    path = write_example_gpkg(folder / f"{gauge}.gpkg")
    with closing(sqlite3.connect(path)) as db, db:
        for table, columns in {
            "divides": ("divide_id", "toid"),
            "flowpaths": ("id", "toid", "divide_id"),
            "nexus": ("id", "toid"),
            "flowpath-attributes": ("id",),
            "divide-attributes": ("divide_id",),
        }.items():
            for column in columns:
                db.execute(
                    f"UPDATE \"{table}\" SET {column}=replace({column}, '-', ?)",
                    (f"-{number}",),
                )
        db.execute(
            'ALTER TABLE "divide-attributes" RENAME COLUMN elev_mean TO "mean.elevation"'
        )
        db.execute(
            'ALTER TABLE "divide-attributes" RENAME COLUMN slope_mean TO "mean.slope"'
        )
    with nc.Dataset(folder / "forcings.nc", "w") as ds:
        ds.neuralngen_interval = "UTC hour start"
        dim = "catchment-id"
        ds.createDimension(dim, 3)
        ds.createDimension("time", len(times))
        ids = ds.createVariable("ids", str, (dim,))
        ids[:] = np.array([f"cat-{number}{i}" for i in [1, 2, 3]], dtype=object)
        t = ds.createVariable("Time", "f8", ("time",))
        t.units = "seconds since 1970-01-01 00:00:00"
        t[:] = times.to_numpy("datetime64[s]").astype(np.int64)
        rain = ds.createVariable("APCP_surface", "f8", (dim, "time"))
        rain.units = "kg m^-2"
        rain[:] = (np.arange(len(times)) + np.arange(3)[:, None]) % 5
        temp = ds.createVariable("TMP_2maboveground", "f8", (dim, "time"))
        temp.units = "K"
        temp[:] = 270 + number + rain[:]
    case = folder / "case.json"
    case.write_text(
        json.dumps(
            {
                "fabric": path.name,
                "mapping": NGIAB_V22,
                "outlet": outlet,
                "observations": "../observations.csv",
                "forcings": "forcings.nc",
                "train_start": "2018-09-02",
                "validation_start": "2018-09-03",
                "test_start": "2018-09-04",
            }
        )
    )
    csv = folder.parent / "observations.csv"
    pd.DataFrame(
        {
            "time": times,
            "location_id": outlet,
            "discharge_m3s": np.arange(len(times)) % 7 + number,
        }
    ).to_csv(csv, index=False)
    csv.with_suffix(".json").write_text(
        json.dumps(
            {
                "start_utc": "2018-09-01",
                "stop_exclusive_utc": "2018-09-05",
                "parameter_code": "00060",
                "output_units": "m^3/s",
                "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                "gauges": {gauge: {"location_id": outlet}},
            }
        )
    )
    return gauge, outlet, case


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ngiab_cases as cases
    import owp_regional
    import train_ngiab_regional as launcher

    monkeypatch.setattr(cases, "CLOCK", pd.date_range("2018-09-01", periods=5))
    monkeypatch.setattr(cases, "REGISTRY", tmp_path / "registry.csv")
    monkeypatch.setattr(cases, "COUNTS", {"train": 2, "reserve": 1})
    monkeypatch.setattr(owp_regional, "MILESTONES", (1, 2))
    monkeypatch.setattr(owp_regional, "CONTEXT", 12)
    monkeypatch.setattr(training, "CHUNK_HOURS", 12)
    monkeypatch.setattr(travel, "HORIZON", 12)

    def instant(study, channel):
        curves = torch.zeros((3, len(study.domain.network), 12), dtype=torch.double)
        curves[:, :, 0] = 1.0
        return curves, [{"location_id": study.gauges[0].location_id}]

    monkeypatch.setattr(travel, "calibrate", instant)
    manifest = tmp_path / "manifest.json"
    plan = {"train": {}, "reserve": {}}
    rows = []
    for i, role in enumerate(("train", "train", "reserve"), start=1):
        gauge, outlet, case = _case(
            tmp_path, i, pd.date_range("2018-09-01", periods=96, freq="h")
        )
        plan[role][gauge] = str(case)
        rows.append({"gauge": gauge, "outlet": outlet, "divides": 3, "role": role})
    pd.DataFrame(rows).to_csv(cases.REGISTRY, index=False)
    manifest.write_text(json.dumps(plan))
    return launcher, manifest, tmp_path / "run"


def test_prepare_resume_score_and_verify(small_run, monkeypatch):
    launcher, manifest, directory = small_run
    reserve = manifest.parent / "01000003/observations.csv"
    original = reserve.read_bytes()
    reserve.unlink()
    launcher.run(manifest, directory, device="cpu", prepare_only=True)
    cached = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    assert not cached["passes"] and cached["progress"] is None
    assert len(cached["travel"]) == 2 and not (directory / "holdout").exists()
    reserve.write_bytes(original)
    monkeypatch.setattr(travel, "calibrate", lambda *a: pytest.fail("recalibrated"))
    summary = launcher.run(manifest, directory, device="cpu")
    assert summary.index.tolist() == ["full", "train", "validation", "test"]
    assert summary.basins.eq(1).all()
    saved = json.loads((directory / "holdout/provenance.json").read_text())
    assert saved["train"] == ["01000001", "01000002"]
    assert saved["holdout"] == ["01000003"]
    assert saved["spinup_hours"] == 24
    assert saved["holdout_stop_exclusive"] == "2018-09-05T00:00:00Z"
    assert str(reserve) in saved["input_sha256"]
    monkeypatch.setattr(
        launcher, "train_regional", lambda *a, **kw: pytest.fail("refit")
    )
    pd.testing.assert_frame_equal(
        launcher.run(manifest, directory, device="cpu"), summary
    )
    reserve.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="USGS record"):
        launcher.run(manifest, directory, device="cpu")


def test_station_order_and_case_binding(small_run):
    launcher, manifest, directory = small_run
    plan = json.loads(manifest.read_text())
    original = manifest.read_text()
    plan["train"] = dict(reversed(plan["train"].items()))
    manifest.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="station roles"):
        launcher.run(manifest, directory, device="cpu")
    manifest.write_text(original)
    path = Path(plan["reserve"]["01000003"])
    path.write_text(json.dumps({**json.loads(path.read_text()), "outlet": "wb-13"}))
    with pytest.raises(ValueError, match="regional case"):
        launcher.run(manifest, directory, device="cpu")
    assert not directory.exists()


@pytest.mark.parametrize("variable", ["APCP_surface", "TMP_2maboveground"])
def test_uniform_weather_rejected_before_training(small_run, variable):
    launcher, manifest, directory = small_run
    path = manifest.parent / "01000002/inputs/forcings.nc"
    with nc.Dataset(path, "r+") as ds:
        # Leave spatial differences outside the fitting dates.
        ds[variable][1:, 24:48] = np.repeat(ds[variable][:1, 24:48], 2, axis=0)
    with pytest.raises(ValueError, match="spatial weather variation"):
        launcher.run(manifest, directory, device="cpu")
    assert not directory.exists()


@pytest.mark.parametrize(
    "field", ["start_utc", "stop_exclusive_utc", "parameter_code", "output_units"]
)
def test_invalid_discharge_metadata_rejected(small_run, field):
    launcher, manifest, _ = small_run
    path = manifest.parent / "01000001/observations.json"
    info = json.loads(path.read_text())
    info[field] = "wrong"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="USGS record"):
        launcher.load_case(path.parent / "inputs/case.json")


def test_hour_ending_weather_rejected(small_run):
    launcher, manifest, _ = small_run
    folder = manifest.parent / "01000001/inputs"
    with nc.Dataset(folder / "forcings.nc", "r+") as ds:
        ds.neuralngen_interval = "UTC hour end"
    with pytest.raises(ValueError, match="UTC hour start"):
        launcher.load_case(folder / "case.json")


@pytest.mark.parametrize("start", [24, 48, 72])
@pytest.mark.parametrize("defect", ["constant", "gaps"])
def test_coverage_check_uses_only_fitting_and_validation(small_run, start, defect):
    launcher, manifest, _ = small_run
    path = manifest.parent / "01000001/observations.csv"
    frame = pd.read_csv(path)
    if defect == "constant":
        frame.loc[start : start + 23, "discharge_m3s"] = 1
    else:
        frame.loc[start : start + 4, "discharge_m3s"] = np.nan
    frame.to_csv(path, index=False)
    info = path.with_suffix(".json")
    meta = json.loads(info.read_text())
    meta["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    info.write_text(json.dumps(meta))
    case = path.parent / "inputs/case.json"
    if start == 72:
        # Never condition a source decision on discharge in the test period.
        launcher.load_case(case)
    else:
        with pytest.raises(ValueError, match="discharge record"):
            launcher.load_case(case)
