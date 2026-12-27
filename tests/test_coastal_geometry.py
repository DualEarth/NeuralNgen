"""Protect the distinction between hydrofabric and supplemental gauge mappings."""

from pathlib import Path
from types import SimpleNamespace

import pytest

gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely", minversion="2")


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_coastal_geometry

    return check_coastal_geometry


@pytest.mark.parametrize(
    "offset,other,inside,expected",
    [
        (110, 150, True, True),
        (110.1, 150, True, False),
        (80, 40, True, False),
        (80, 80, True, False),
        (20, 150, False, False),
    ],
)
def test_nearest_terminal_and_own_divide(audit, offset, other, inside, expected):
    station = SimpleNamespace(name="site", terminal="a", geometry=shapely.Point(0, 0))
    paths = gpd.GeoDataFrame(
        {"divide_id": ["left", "right"]},
        index=["a", "b"],
        geometry=[shapely.LineString([(x, -1), (x, 1)]) for x in (offset, other)],
        crs=5070,
    )
    home, neighbor = shapely.box(-10, -10, 10, 10), shapely.box(10, -10, 30, 10)
    divides = gpd.GeoDataFrame(
        index=["left", "right"],
        geometry=[home, neighbor] if inside else [neighbor, home],
        crs=5070,
    )
    if expected:
        assert audit.spatial_match(station, paths, divides) == "left"
    else:
        with pytest.raises(ValueError):
            audit.spatial_match(station, paths, divides)


def test_duplicate_gauge_cannot_override_crosswalk(audit, tmp_path, monkeypatch):
    for name in ("stations.csv", "supplemental.csv", "coordinates.csv"):
        (tmp_path / name).write_bytes((audit.CONFIG / name).read_bytes())
    direct = tmp_path / "stations.csv"
    with direct.open("a") as stream:
        stream.write("11113500,Test,wb-3325637,12,103.614750,38.4\n")
    monkeypatch.setattr(audit, "CONFIG", tmp_path)
    with pytest.raises(ValueError, match="overlapping"):
        audit.inventory()


def test_separate_reports_and_spatial_independence(audit, tmp_path, monkeypatch):
    direct, first, second = "11141280", "11136600", "11113500"
    for name in (direct, first, second):
        folder = tmp_path / "coastal" / name / "inputs"
        folder.mkdir(parents=True)
        (folder / "case.json").touch()
    footprints = {
        direct: shapely.box(-2, 0, -1, 1),
        first: shapely.box(0, 0, 1, 1),
        second: shapely.box(1, 0, 2, 1),
    }
    keys = {site: {site} for site in footprints}

    def fake_case(path, station):
        site = station.name
        return {"gauge": site}, keys[site], footprints[site]

    monkeypatch.setattr(audit, "check_case", fake_case)
    monkeypatch.setattr(
        audit, "references", lambda *_: [(direct, keys[direct], footprints[direct])]
    )
    assert audit.check_all(tmp_path).gauge.tolist() == [direct]
    extra = audit.check_all(tmp_path, supplemental=True)
    assert set(extra.gauge) == {first, second}
    assert (extra.other_basins_checked == 2).all()
    assert audit.SUPPLEMENTAL_OUTPUT != audit.OUTPUT
    keys[first].add(direct)
    with pytest.raises(ValueError, match="shared IDs"):
        audit.check_all(tmp_path, supplemental=True)
    keys[first].remove(direct)
    footprints[first] = footprints[second]
    with pytest.raises(ValueError, match="overlaps"):
        audit.check_all(tmp_path, supplemental=True)
