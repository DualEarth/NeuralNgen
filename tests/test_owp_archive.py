"""Strict early-history repair with the original scoring clock held fixed."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def archive(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import owp_archive

    return owp_archive


def test_replacement_keeps_observed_values_and_marks_hours(archive):
    hours = pd.date_range("2005-09-25", periods=4, freq="h")
    obs = pd.DataFrame(
        {
            "APCP_surface": [0.0, np.nan, 2.0, 3.0],
            "TMP_2maboveground": [284.0, 285.0, np.nan, 287.0],
        },
        index=hours,
    )
    alternate = pd.DataFrame(
        {
            "temperature": [np.nan, 20.0, 16.0, 0.0],
            "total_precipitation": [1.0, 2.0, 0.0, 0.0],
        },
        index=hours,
    )
    out, mask, ledger = archive.repair_history(obs, alternate)
    np.testing.assert_allclose(
        out.numpy(), [[0.0, 284.0], [2.0, 285.0], [2.0, 289.15], [3.0, 287.0]]
    )
    assert np.isnan(obs.iloc[1, 0])
    assert mask.tolist() == [False, True, True, False]
    assert [r["feature"] for r in ledger] == list(archive.DYNAMIC_INPUTS)
    assert ledger[0]["utc"] == "2005-09-25T01:00:00Z"
    with pytest.raises(ValueError, match="aligned"):
        archive.repair_history(obs, alternate.iloc[::-1])
    with pytest.raises(ValueError, match="invalid"):
        archive.repair_history(obs, alternate.assign(temperature=np.nan))
    shifted = hours + pd.DateOffset(years=5)
    with pytest.raises(ValueError, match="historical prefix"):
        archive.repair_history(obs.set_axis(shifted), alternate.set_axis(shifted))
    with pytest.raises(ValueError, match="exceeds"):
        archive.repair_history(pd.concat([obs] * 61), pd.concat([alternate] * 61))


def test_hourly_backup_matches_gauge_and_utc(archive, tmp_path):
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "nldas.nc"
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("basin", 2)
        ds.createDimension("date", 8)
        dates = ds.createVariable("date", "i8", ("date",))
        dates.units = "hours since 2000-10-01 00:00:00"
        dates.calendar = "proleptic_gregorian"
        dates[:] = np.arange(8)
        ds.createVariable("basin", str, ("basin",))[:] = np.array(
            ["00012345", "00013456"], dtype=object
        )
        for k in ("temperature", "total_precipitation"):
            ds.createVariable(k, "f4", ("basin", "date"))[:] = np.arange(16).reshape(
                2, 8
            )
    hours = pd.date_range("2000-10-01 04:00", periods=3, freq="h")
    result = archive._alternate(path, "00013456", hours)
    assert result.temperature.tolist() == [12.0, 13.0, 14.0]
    assert result.index.equals(hours)
    with pytest.raises(ValueError, match="Need one"):
        archive._alternate(path, "00088888", hours)
    with pytest.raises(ValueError, match="clock"):
        archive._alternate(path, "00013456", hours + pd.Timedelta(hours=3))


def test_holdout_calendar_preflight_checks_metadata_only(archive):
    import train_owp_snow as launcher

    with pytest.raises(ValueError, match="30 epochs"):
        launcher.check_split({"epochs": 30.0}, regional=True)
    cfg = {
        "camels_hourly": {"start": archive.ORIGINAL[0], "stop": archive.HOLDOUT_STOP},
        "train_start": archive.ORIGINAL[1],
        "validation_start": archive.ORIGINAL[2],
        "test_start": archive.ORIGINAL[3],
    }
    assert archive.case_clock(cfg, holdout=True)[-1] == pd.Timestamp(
        archive.HOLDOUT_STOP
    )
    cfg["camels_hourly"]["stop"] = "2012-10-01T01:00:00Z"
    with pytest.raises(ValueError, match="complete OWP holdout year"):
        archive.case_clock(cfg, holdout=True)
    cfg["test_start"] = "2012-09-30T23:00:00Z"
    with pytest.raises(ValueError, match="calendar"):
        archive.case_clock(cfg)
