"""CAMELS hourly forcing and true outlet flow over a real routing graph."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.dataset.hourlycamelsus import HourlyCamelsDataset
from neuralngen.distributed.data import load_domain, load_routing_domain, load_study
from neuralngen.distributed.fabric import write_example_gpkg
from neuralngen.distributed.training import DistributedLSTM, train
from neuralngen.utils.config import Config

GAUGE = "01234567"
WEATHER = f"hourly/aorc_hourly/{GAUGE}_aorc.csv"
FLOW = f"hourly/usgs_streamflow/{GAUGE}-usgs-hourly.csv"
HEADER = f"basin_mean_forcing/nldas/01/{GAUGE}_lump_nldas_forcing_leap.txt"


@pytest.fixture
def case(tmp_path):
    fabric = write_example_gpkg(tmp_path / "test.gpkg")
    with closing(sqlite3.connect(fabric)) as db, db:
        db.executescript(f"""
            ALTER TABLE "flowpath-attributes" ADD COLUMN toid TEXT;
            UPDATE "flowpath-attributes" SET toid=(SELECT f.toid FROM flowpaths f WHERE f.id="flowpath-attributes".id);
            ALTER TABLE "flowpath-attributes" ADD COLUMN gage TEXT;
            ALTER TABLE "flowpath-attributes" ADD COLUMN gage_nex_id TEXT;
            UPDATE "flowpath-attributes" SET gage='{GAUGE}',gage_nex_id=toid WHERE id='wb-1';
            ALTER TABLE "divide-attributes" RENAME COLUMN elev_mean TO "mean.elevation";
            ALTER TABLE "divide-attributes" RENAME COLUMN slope_mean TO "mean.slope";
        """)
    for file in (WEATHER, FLOW, HEADER):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / HEADER).write_text("42\n123\n36000000\n")
    (tmp_path / "camels_attributes_v2.0").mkdir()
    (tmp_path / "camels_attributes_v2.0/camels_owp.txt").write_text(
        f"gauge_id;area_sqkm\n{GAUGE};30\n"
    )
    dates = pd.date_range("2004-02-28 20:00", periods=20, freq="h")
    rain = np.arange(20) * 0.125
    rain[0] = np.nan  # A gap outside the requested window must be harmless.
    pd.DataFrame(
        {"time": dates, "TMP_2maboveground": 273 + np.arange(20), "APCP_surface": rain}
    ).to_csv(tmp_path / WEATHER, index=False)
    obs = 0.05 * np.arange(20)
    obs[4] = -999
    pd.DataFrame({"date": dates, "QObs(mm/h)": obs, "utcoffset(h)": -5}).drop(
        index=7
    ).to_csv(tmp_path / FLOW, index=False)
    (tmp_path / "lumped.yml").write_text(
        "dataset: hourly_camels_us\n"
        "data_dir: .\n"
        "forcings: aorc_hourly\n"
        "dynamic_inputs: [APCP_surface, TMP_2maboveground]\n"
        "target_variables: [QObs(mm/h)]\n"
    )
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            {
                "fabric": fabric.name,
                "outlet": "nex-3",
                "camels_hourly": {
                    "config": "lumped.yml",
                    "gauge_id": GAUGE,
                    "start": str(dates[1]),
                    "stop": str(dates[19]),
                },
                "train_start": str(dates[3]),
                "validation_start": str(dates[11]),
                "test_start": str(dates[15]),
                "mapping": {
                    "elev_mean": {"column": "mean.elevation", "factor": 0.01},
                    "slope_mean": {
                        "column": "mean.slope",
                        "degrees": True,
                        "factor": 10,
                    },
                },
            }
        )
    )
    return path


def test_shared_camels_inputs_match_lumped_and_route_once(case):
    study = load_study(case)
    domain = study.domain
    assert study.gauges[0].faces == (0, 1)
    assert study.gauges[0].area_km2 == 30
    assert study.camels_source["normalization_area_m2"] == 36_000_000
    assert study.camels_source["gauge_id"] == GAUGE
    assert domain.times.equals(load_routing_domain(case).times)
    assert domain.forcing.shape == (2, 18, 2)
    assert domain.forcing.stride(0) == 0
    # Exercise the actual lumped reader on the same archive.
    reader = HourlyCamelsDataset.__new__(HourlyCamelsDataset)
    reader.cfg = Config(case.parent / "lumped.yml")
    reader.cfg.data_dir = case.parent
    reader.files = {}
    frame = reader._load_basin_data(GAUGE).loc[domain.times]
    for row in domain.forcing:
        np.testing.assert_array_equal(
            row.numpy(), frame[["APCP_surface", "TMP_2maboveground"]].to_numpy()
        )
    np.testing.assert_allclose(
        study.observed[0].numpy(), frame["QObs(mm/h)"] * 10, equal_nan=True
    )
    assert study.observed[0, 3].isnan() and study.observed[0, 6].isnan()
    np.testing.assert_allclose(domain.attributes[:, 0], [5.1, 3.2])
    np.testing.assert_allclose(
        domain.attributes[:, 1], 10 * np.tan(np.deg2rad([25, 17]))
    )
    system = DistributedLSTM(study.new_model(), domain).eval()
    with torch.no_grad():
        result = system(domain.forcing)
    assert result.state.lstm[0].shape[1] == 2
    assert not torch.equal(result.state.lstm[0][:, 0], result.state.lstm[0][:, 1])
    torch.testing.assert_close(
        study.gauge_discharge(result.discharge_m3s)[0], result.discharge_m3s.sum(0)
    )


def test_camels_train_and_inference_without_gauge_records(case):
    run = case.parent / "run"
    study = load_study(case)
    train(study, run, epochs=1)
    info = json.loads((run / "study.json").read_text())
    assert info["camels_hourly"] == study.camels_source
    assert info["training_observations"] == [6]
    (case.parent / FLOW).unlink()
    (case.parent / HEADER).unlink()
    torch.testing.assert_close(load_domain(case).forcing, study.domain.forcing)
    with pytest.raises(ValueError, match="usgs-hourly"):
        load_study(case)


@pytest.mark.parametrize("source", [WEATHER, FLOW])
@pytest.mark.parametrize(
    "issue", ["wide", "short", "ambiguous", "clock_only", "duplicate"]
)
def test_camels_source_integrity(case, source, issue):
    path = case.parent / source
    lines = path.read_text().splitlines()
    if issue == "wide":
        # A usecols projection can silently treat temperature as rain.
        lines[1:] = [line.replace(",", ",310,", 1) for line in lines[1:]]
    elif issue == "short":
        lines[6] = lines[6].rsplit(",", 1)[0]
    elif issue == "ambiguous":
        frame = pd.read_csv(path)
        dates = pd.to_datetime(frame.iloc[:, 0])
        frame.iloc[:, 0] = dates.dt.strftime("%m/%d/%Y %H:%M:%S")
        lines = frame.to_csv(index=False).splitlines()
    elif issue == "clock_only":
        lines[1:] = [line[11:] for line in lines[5:]]
    elif issue == "duplicate":
        lines[0] += "," + lines[0].split(",")[1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="CSV row|ISO UTC hour|exactly one"):
        load_study(case)


def test_camels_reject_stale_gauge_reach(case):
    # The attribute table points at the expected nexus but the assigned
    # reach in the actual flowpaths layer is downstream of the closure.
    with closing(sqlite3.connect(case.parent / "test.gpkg")) as db, db:
        db.execute('UPDATE "flowpath-attributes" SET gage=NULL')
        db.execute(
            """UPDATE "flowpath-attributes" SET gage=?,gage_nex_id='nex-3',
               toid='nex-3' WHERE id='wb-3'""",
            (GAUGE,),
        )
    with pytest.raises(ValueError, match="Cannot confirm"):
        load_study(case)


def test_camels_checks_the_clock_across_reader_blocks(case):
    expected = load_study(case).domain.forcing
    path = case.parent / WEATHER
    header, *rows = path.read_text().splitlines()
    # Put the first requested hour directly after a 32,768-row block.
    dates = pd.date_range(end=rows[0].split(",")[0], periods=32768, freq="h")
    prefix = header + "\n" + "".join(f"{date},273,0\n" for date in dates)
    path.write_text(prefix + "\n".join(rows[1:]) + "\n")
    torch.testing.assert_close(load_study(case).domain.forcing, expected)
    path.write_text(prefix + "\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="ordered unique"):
        load_study(case)


def test_camels_crosswalk_optional_and_area_in_square_metres(case):
    expected = load_study(case).observed
    header = case.parent / HEADER
    header.write_text("42\n123\n36\n")
    with pytest.raises(ValueError, match="Check units"):
        load_study(case)
    header.write_text("42\n123\n36000000\n")
    (case.parent / "camels_attributes_v2.0/camels_owp.txt").unlink()
    torch.testing.assert_close(load_study(case).observed, expected, equal_nan=True)


@pytest.mark.parametrize(
    "issue,match",
    [
        ("masked", "APCP_surface"),
        ("missing", "APCP_surface"),
        ("repeated", "ordered unique"),
        ("bad_area", "Nonpositive"),
        ("gauge", "eight-digit"),
        ("outlet", "area mismatch"),
        ("unrelated", "Cannot confirm"),
        ("ambiguous", "explicit outlet"),
        ("duplicate", "Expected one"),
        ("offset", "valid UTC hour"),
        ("bad_config", "AORC config"),
        ("incomplete_config", "AORC config"),
    ],
)
def test_camels_case_guards(case, issue, match):
    config = json.loads(case.read_text())
    weather = case.parent / WEATHER
    if issue in {"masked", "missing", "repeated"}:
        frame = pd.read_csv(weather)
        if issue == "masked":
            frame.loc[3, "APCP_surface"] = -1
        if issue == "missing":
            frame = frame.drop(index=3)
        if issue == "repeated":
            frame.loc[3, "time"] = frame.loc[2, "time"]
        frame.to_csv(weather, index=False)
    elif issue == "bad_area":
        (case.parent / HEADER).write_text("42\n123\n0\n")
    elif issue == "gauge":
        config["camels_hourly"]["gauge_id"] = 1234567
    elif issue == "outlet":
        config["outlet"] = "wb-1"
    elif issue == "unrelated":
        config["outlet"] = "wb-3"
    elif issue == "ambiguous":
        config["forcings"] = "forcing.csv"
    elif issue == "duplicate":
        (weather.parent / f"{GAUGE}_other.csv").write_text(weather.read_text())
    elif issue == "offset":
        config["camels_hourly"]["start"] = "2004-02-28 22:00+00:60"
    elif issue == "bad_config":
        cfg = case.parent / "lumped.yml"
        cfg.write_text(cfg.read_text().replace("aorc_hourly", "nldas_hourly"))
    elif issue == "incomplete_config":
        cfg = case.parent / "lumped.yml"
        cfg.write_text(cfg.read_text().replace("target_variables", "targets"))
    case.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=match):
        load_study(case)


@pytest.mark.parametrize("source", [WEATHER, FLOW])
def test_camels_iso_spelling_can_vary_within_one_block(case, source):
    reference = load_study(case)
    path = case.parent / source
    lines = path.read_text().splitlines()
    for i in (1, 4, 10):
        stamp, values = lines[i].split(",", 1)
        lines[i] = stamp[:16].replace(" ", "T") + "," + values
    path.write_text("\n".join(lines) + "\n")
    loaded = load_study(case)
    assert loaded.domain.times.equals(reference.domain.times)
    torch.testing.assert_close(loaded.domain.forcing, reference.domain.forcing)
    torch.testing.assert_close(loaded.observed, reference.observed, equal_nan=True)


@pytest.mark.parametrize("source", [WEATHER, FLOW])
def test_camels_decodes_values_only_in_requested_interval(case, source):
    expected = load_study(case)
    path = case.parent / source
    lines = path.read_text().splitlines()
    for index in (1, -1):
        fields = lines[index].split(",")
        fields[1] = "offline"
        lines[index] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    loaded = load_study(case)
    torch.testing.assert_close(expected.observed, loaded.observed, equal_nan=True)
    torch.testing.assert_close(expected.domain.forcing, loaded.domain.forcing)
    # Changing the same quantity within the requested interval is an error.
    fields = lines[2].split(",")
    fields[1] = "offline"
    lines[2] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        load_study(case)


@pytest.mark.parametrize("source", [WEATHER, FLOW])
@pytest.mark.parametrize("bad", ["calendar", "repeated", "width", "empty"])
def test_camels_outside_interval_still_checks_file_integrity(case, source, bad):
    path = case.parent / source
    lines = path.read_text().splitlines()
    if bad == "calendar":
        lines[-1] = "2004-02-30 00:00:00," + lines[-1].split(",", 1)[1]
    elif bad == "repeated":
        lines.append(lines[-1])
    elif bad == "width":
        lines[1] += ",0"
    else:
        lines = lines[:1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        load_study(case)


def test_camels_disjoint_observations_and_disjoint_forcing(case):
    for source in (FLOW, WEATHER):
        path = case.parent / source
        path.write_text(path.read_text().replace("2004-", "2000-"))
    with pytest.raises(ValueError, match="Missing or invalid APCP_surface"):
        load_study(case)
    path = case.parent / WEATHER
    path.write_text(path.read_text().replace("2000-", "2004-"))
    assert load_study(case).observed.isnan().all()


def test_camels_full_file_and_subinterval_agree(case):
    short = load_study(case)
    cfg = json.loads(case.read_text())
    cfg["camels_hourly"].update(start="2004-02-28T20:00", stop="2004-02-29T16:00")
    path = case.parent / WEATHER
    frame = pd.read_csv(path)
    frame.loc[0, "APCP_surface"] = 0.0
    frame.to_csv(path, index=False)
    case.write_text(json.dumps(cfg))
    full = load_study(case)
    assert full.domain.times[1:-1].equals(short.domain.times)
    torch.testing.assert_close(full.domain.forcing[:, 1:-1], short.domain.forcing)
    torch.testing.assert_close(full.observed[:, 1:-1], short.observed, equal_nan=True)


@pytest.mark.parametrize("source", [WEATHER, FLOW])
def test_embedded_nul_rejected_before_numeric_conversion(case, source):
    path = case.parent / source
    rows = path.read_text().splitlines()
    rows[3] = rows[3].split(",", 1)[0] + ",1\x00.5" + rows[3].split(",", 1)[1][1:]
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="NUL"):
        load_study(case)
