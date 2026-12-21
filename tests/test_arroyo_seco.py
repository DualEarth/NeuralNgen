"""Offline checks for the Pasadena station and the joint study inputs."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("data_processing.subset")
    pytest.importorskip("data_processing.forcings")
    pytest.importorskip("zarr")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_arroyo_seco

    return prepare_arroyo_seco


def test_pasadena_only_and_matching_dates(pilot, monkeypatch, tmp_path):
    root = tmp_path / "arroyo_seco"
    calls = []

    def station(folder, gauge, start, stop):
        assert (folder, gauge, start, stop) == (
            root,
            "11098000",
            date(2018, 9, 1),
            date(2024, 6, 1),
        )
        calls.append(gauge)
        return pd.Series([0.125], index=pd.date_range(start, periods=1, tz="UTC")), {}

    def prepare(source, folder, *, basin):
        assert source.name == "conus_nextgen.gpkg" and folder == root
        assert (basin.name, basin.outlet, basin.divides) == (
            "arroyo_seco",
            "nex-3333054",
            6,
        )
        assert basin.area_km2 == pytest.approx(42.5583)
        (folder / "inputs").mkdir()
        return folder / "inputs" / "case.json"

    monkeypatch.setattr(pilot.carmel_observations, "_station", station)
    monkeypatch.setattr(pilot, "prepare", prepare)
    assert pilot.prepare_pasadena(root) == root / "inputs" / "case.json"
    records = pd.read_csv(root / "observations.csv")
    assert records.location_id.tolist() == ["nex-3333054"]
    assert records.discharge_m3s.tolist() == [0.125]
    metadata = json.loads((root / "observations.json").read_text())
    assert metadata["gauges"] == {"11098000": {"location_id": "nex-3333054"}}
    with pytest.raises(FileExistsError):
        pilot.prepare_pasadena(root)
    assert calls == ["11098000"]


@pytest.mark.parametrize("area", [[8.775] * 4, [5.85] * 6])
def test_missing_tributaries_rejected(pilot, tmp_path, monkeypatch, area):
    import prepare_carmel

    class Network:
        area_km2 = area

        def __len__(self):
            return len(area)

    def load(path, *, outlet):
        assert outlet == "nex-3333054"
        return Network()

    monkeypatch.setattr(prepare_carmel, "load_network", load)
    with pytest.raises(ValueError, match="verified arroyo_seco"):
        prepare_carmel.build_subset(
            tmp_path / "national", tmp_path / "out", pilot.ARROYO_SECO
        )
    assert not (tmp_path / "out").exists()
