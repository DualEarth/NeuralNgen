"""Catchment and gauge isolation for the OWP snow sample."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from neuralngen.distributed.camels import CamelsHourly, match_branches
from neuralngen.distributed.fabric import load_network


@pytest.fixture
def prepare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_owp_snow

    return prepare_owp_snow


def test_priority_excludes_upstream_and_downstream_training(prepare):
    a, b, c, d, e = (f"{i:08d}" for i in range(5))
    footprints = {a: {1}, b: {1, 2}, c: {1, 2, 3}, d: {4}, e: {1, 2, 5}}
    assert prepare.split([a, b, c, d, d], [b, b, e], footprints) == ([d], [b, e])
    with pytest.raises(ValueError, match="eight-digit"):
        prepare.split(["12345"], [b], footprints)


def test_exact_area_requires_unique_complete_branches():
    assert match_branches({"b": 2, "c": 5, "a": 1}, 3) == ("a", "b")
    for target in [3, 4.5]:
        with pytest.raises(ValueError, match="unique"):
            match_branches({"a": 1, "b": 2, "c": 3}, target)


def test_sibling_tag_is_preserved_only_for_verified_cut(prepare, tmp_path):
    gauge = "00000001"
    folder = tmp_path / gauge
    with closing(sqlite3.connect(":memory:")) as db:
        for table, (columns, _) in prepare.TABLES.items():
            db.execute(f'CREATE TABLE "{table}" ({columns})')
        db.executescript("""
            CREATE TABLE gauges(hl_link,id,nex_id);
            INSERT INTO gauges VALUES('00000001','wb-2','nx');
            INSERT INTO nexus VALUES ('a','wb-1'), ('nx',NULL);
            INSERT INTO flowpaths VALUES
                ('wb-0','a','cat-0',1,1),
                ('wb-1','nx','cat-1',3,4),
                ('wb-2','nx','cat-2',2,2),
                ('wb-3','nx','cat-3',7,7);
            INSERT INTO divides SELECT id,areasqkm,divide_id,toid FROM flowpaths;
            INSERT INTO "divide-attributes" SELECT divide_id,123,4 FROM flowpaths;
            INSERT INTO "flowpath-attributes" SELECT id,toid,
                CASE WHEN id='wb-2' THEN '00000001' END,toid,NULL,NULL,
                500,5,0.005,0.03,1,7,11,0.04,1 FROM flowpaths;
        """)
        divides, record = prepare.extract(db, gauge, 11, folder)
    assert divides == {"cat-0", "cat-1", "cat-3"}
    assert record["faces"] == "wb-1 wb-3" and record["tag"] == "wb-2"
    fabric = folder / "network.sqlite"
    net = load_network(fabric, outlet="nx")
    assert set(net.divide_ids) == divides
    source = CamelsHourly(gauge, folder, folder, folder, pd.DatetimeIndex([]), 11)
    source.check_outlet(fabric, "nx", net)
    with closing(sqlite3.connect(fabric)) as db, db:
        db.execute("UPDATE camels_branches SET area_km2=11 WHERE id='wb-2'")
    with pytest.raises(ValueError, match="unique"):
        source.check_outlet(fabric, "nx", net)
    with closing(sqlite3.connect(fabric)) as db, db:
        db.execute("DROP TABLE camels_branches")
    with pytest.raises(ValueError, match="Cannot confirm"):
        source.check_outlet(fabric, "nx", net)
