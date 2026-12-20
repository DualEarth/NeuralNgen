"""Portable graph and attribute tests using a synthetic confluence."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from neuralngen.distributed.attributes import NGIAB_V22, check_divides, load_attributes
from neuralngen.distributed.fabric import (
    CompoundSection,
    load_network,
    write_example_gpkg,
)


@pytest.fixture
def gpkg(tmp_path):
    return write_example_gpkg(tmp_path / "subset #3.gpkg")


def modify(path, sql):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(sql)


def test_confluence_order_and_readonly(gpkg):
    before = gpkg.read_bytes()
    network = load_network(gpkg)
    assert network.divide_ids == ("cat-1", "cat-2", "cat-3")
    assert network.reach_ids == ("wb-1", "wb-2", "wb-3")
    assert network.nexus_ids == ("nex-3", "nex-3", "tnx-0")
    assert network.downstream == (2, 2, -1)
    assert network.upstream_area_km2 == (10.0, 20.0, 45.0)
    assert network.length_m == (3000.0, 4000.0, 5000.0)
    assert network.width_m == (4.0, 6.0, 9.0)
    assert network.slope == (0.002, 0.0015, 0.001)
    assert network.manning_n == (0.035, 0.035, 0.035)
    assert load_network(gpkg, outlet="wb-3") == network
    # A reach that discharges to a shared nexus excludes its sibling.
    cut = load_network(gpkg, outlet="wb-1")
    assert cut.reach_ids == ("wb-1",)
    assert cut.downstream == (-1,)
    with pytest.raises(ValueError, match="Unknown outlet"):
        load_network(gpkg, outlet="wb-1' OR 1=1 --")
    with pytest.raises(FileExistsError):
        write_example_gpkg(gpkg)
    assert gpkg.read_bytes() == before


def test_nexus_cut_uses_every_branch_and_excludes_receiver(gpkg):
    original = load_network(gpkg)
    assert load_network(gpkg, outlet="tnx-0") == original
    branches = load_network(gpkg, outlet="nex-3")
    assert branches.reach_ids == ("wb-1", "wb-2")
    assert branches.downstream == (-1, -1)
    assert branches.nexus_ids == ("nex-3", "nex-3")
    assert branches.upstream_area_km2 == (10, 20)
    # A valid subset may already be cut at the common receiving nexus.
    modify(
        gpkg,
        """
        DELETE FROM flowpaths WHERE id='wb-3';
        DELETE FROM divides WHERE divide_id='cat-3';
        DELETE FROM "flowpath-attributes" WHERE id='wb-3';
    """,
    )
    assert load_network(gpkg) == branches
    with pytest.raises(ValueError, match="No incoming flowpaths"):
        load_network(gpkg, outlet="tnx-0")


def test_nexus_cut_preserves_ancestor_area_and_each_terminal_face(gpkg):
    modify(
        gpkg,
        """
        INSERT INTO flowpaths VALUES ('wb-4','nex-1','cat-4');
        INSERT INTO divides VALUES ('cat-4','nex-1',7);
        INSERT INTO nexus VALUES ('nex-1','wb-1'), ('nex-3','wb-3');
        INSERT INTO "flowpath-attributes" VALUES ('wb-4',2100,2,0.001,0.03,NULL);
        ALTER TABLE flowpaths ADD COLUMN tot_drainage_areasqkm REAL;
        UPDATE flowpaths SET tot_drainage_areasqkm=37 WHERE id='wb-1';
    """,
    )
    net = load_network(gpkg, outlet="nex-3")
    # One headwater is also a terminal. Terminals need not be adjacent.
    assert net.reach_ids == ("wb-2", "wb-4", "wb-1")
    assert net.downstream == (-1, 2, -1)
    assert net.nexus_ids == ("nex-3", "nex-1", "nex-3")
    assert net.upstream_area_km2 == (20, 7, 17)
    assert (
        sum(a for a, d in zip(net.upstream_area_km2, net.downstream) if d == -1) == 37
    )
    # A reach cut only includes its own upstream area. One aggregate source
    # total includes a sibling, a pattern in the national v2.2 file.
    with pytest.warns(UserWarning, match="drains 17"):
        single = load_network(gpkg, outlet="wb-1")
    assert single.reach_ids == ("wb-4", "wb-1")


@pytest.mark.parametrize(
    ("sql", "outlet", "message"),
    [
        ("INSERT INTO nexus VALUES ('wb-1','wb-2')", "wb-1", "Ambiguous outlet"),
        ("INSERT INTO nexus VALUES ('nex-3','wb-2')", "nex-3", "conflicting nexus"),
        ("UPDATE nexus SET toid='wb-1' WHERE id='tnx-0'", "nex-3", "Cycle"),
        ("UPDATE nexus SET toid='wb-2' WHERE id='nex-3'", "nex-3", "Cycle"),
        (
            "UPDATE flowpaths SET toid='other' WHERE id='wb-1'; INSERT INTO nexus VALUES ('other','wb-3')",
            "other",
            "disagree",
        ),
    ],
)
def test_invalid_nexus_outlet(gpkg, sql, outlet, message):
    modify(gpkg, sql)
    with pytest.raises(ValueError, match=message):
        load_network(gpkg, outlet=outlet)


def test_direct_network_requires_one_common_outlet_nexus(gpkg):
    net = load_network(gpkg, outlet="nex-3")
    with pytest.raises(ValueError, match="single outlet nexus"):
        replace(net, nexus_ids=("tnx-1", "tnx-2"))
    with pytest.raises(ValueError, match="Ambiguous"):
        replace(net, nexus_ids=("wb-1", "wb-1"))


def test_national_terminal_sentinel_is_not_a_reach(gpkg):
    # The national file uses wb-0 as the receiver at every terminal nexus.
    # A typo must fail before traversing even an unrelated malformed branch.
    modify(gpkg, "INSERT INTO flowpaths VALUES (' ', 'tnx-0', 'cat-other')")
    with pytest.raises(ValueError, match="Unknown outlet wb-0"):
        load_network(gpkg, outlet="wb-0")
    assert len(load_network(gpkg, outlet="wb-3")) == 3


def test_real_fabric_duplicate_rows_and_cut_warning(gpkg):
    # Real v2.2 can repeat the same physical geometry for several gauges.
    original = load_network(gpkg)
    modify(
        gpkg,
        """
        INSERT INTO nexus SELECT * FROM nexus;
        INSERT INTO "flowpath-attributes" SELECT * FROM "flowpath-attributes";
        ALTER TABLE flowpaths ADD COLUMN tot_drainage_areasqkm REAL;
        UPDATE flowpaths SET tot_drainage_areasqkm=100 WHERE id='wb-3';
    """,
    )
    with pytest.warns(UserWarning, match="drains 45"):
        assert load_network(gpkg) == original


@pytest.mark.parametrize(
    ("statement", "error"),
    [
        ("UPDATE nexus SET toid='wb-1' WHERE id='tnx-0'", "Cycle"),
        ("INSERT INTO nexus VALUES ('nex-3','wb-2')", "conflicting nexus"),
        ("UPDATE nexus SET toid='wb-999' WHERE id='nex-3'", "single outlet"),
        ("DELETE FROM nexus WHERE id='nex-3'", "Missing nexus"),
        ("UPDATE divides SET toid='nex-999' WHERE divide_id='cat-1'", "disagree"),
        ("DELETE FROM divides WHERE divide_id='cat-1'", "Missing divide"),
        ("INSERT INTO divides VALUES ('cat-4','nx-4',10)", "Unrouted divides"),
        ("DELETE FROM 'flowpath-attributes' WHERE id='wb-3'", "Missing channel"),
        (
            "UPDATE 'flowpath-attributes' SET WaterbodyID='123' WHERE id='wb-1'",
            "Lake routing",
        ),
        ("UPDATE 'flowpath-attributes' SET BtmWdth=0 WHERE id='wb-1'", "width_m"),
        ("UPDATE 'flowpath-attributes' SET So=NULL WHERE id='wb-1'", "slope"),
        (
            "ALTER TABLE 'flowpath-attributes' ADD COLUMN toid TEXT DEFAULT 'nex-other'",
            "disagree",
        ),
        (
            "INSERT INTO 'flowpath-attributes' VALUES('wb-3',4000,6,0.0015,0.035,NULL)",
            "conflicting channel",
        ),
    ],
)
def test_invalid_networks(gpkg, statement, error):
    modify(gpkg, statement)
    with pytest.raises(ValueError, match=error):
        load_network(gpkg)


def test_cycle_is_detected_inside_recursive_cut(gpkg):
    modify(gpkg, "UPDATE nexus SET toid='wb-1' WHERE id='tnx-0'")
    with pytest.raises(ValueError, match="Cycle"):
        load_network(gpkg, outlet="wb-3")


def test_legacy_and_v4_gpkg(gpkg):
    original = load_network(gpkg)
    modify(gpkg, 'ALTER TABLE "flowpath-attributes" RENAME TO flowpath_attributes;')
    assert load_network(gpkg) == original
    modify(
        gpkg,
        """
        ALTER TABLE nexus RENAME COLUMN id TO nexus_id;
        ALTER TABLE nexus RENAME COLUMN toid TO nexus_toid;
        ALTER TABLE flowpaths RENAME COLUMN id TO flowpath_id;
        ALTER TABLE flowpaths RENAME COLUMN toid TO flowpath_toid;
        ALTER TABLE flowpath_attributes RENAME COLUMN id TO flowpath_id;
        ALTER TABLE flowpath_attributes RENAME COLUMN Length_m TO lengthm;
        ALTER TABLE divides ADD COLUMN flowpath_id TEXT;
        UPDATE divides SET flowpath_id = (SELECT flowpath_id FROM flowpaths f WHERE f.divide_id=divides.divide_id);
    """,
    )
    # V4 beta lacks divides.flowpath_toid, while V4 has it.
    assert load_network(gpkg, outlet="wb-3") == original
    modify(gpkg, "ALTER TABLE divides RENAME COLUMN toid TO legacy_id")
    check_divides(gpkg, original)
    assert load_network(gpkg, outlet="nex-3").downstream == (-1, -1)
    modify(gpkg, "ALTER TABLE divides RENAME COLUMN legacy_id TO flowpath_toid")
    assert load_network(gpkg, outlet="wb-3") == original
    check_divides(gpkg, original)
    modify(
        gpkg,
        "ALTER TABLE flowpaths ADD COLUMN ibt INTEGER; UPDATE flowpaths SET ibt=1 WHERE flowpath_id='wb-1'",
    )
    with pytest.raises(ValueError, match="transfer"):
        load_network(gpkg)


def test_network_direct_construction(gpkg):
    net = load_network(gpkg)
    with pytest.raises(ValueError, match="index"):
        replace(net, downstream=[2, 1, -1])
    with pytest.raises(ValueError, match="unique"):
        replace(net, divide_ids=("cat-1", "cat-1", "cat-3"))
    with pytest.raises(ValueError, match="area_km2"):
        replace(net, area_km2=[1.0, np.inf, 3.0])


def _add_widths(gpkg):
    modify(
        gpkg,
        """
        ALTER TABLE "flowpath-attributes" ADD COLUMN TopWdth REAL;
        ALTER TABLE "flowpath-attributes" ADD COLUMN TopWdthCC REAL;
        ALTER TABLE "flowpath-attributes" ADD COLUMN nCC REAL;
        UPDATE "flowpath-attributes" SET TopWdth=8,TopWdthCC=24,nCC=0.06 WHERE id='wb-1';
        UPDATE "flowpath-attributes" SET TopWdth=12,TopWdthCC=36,nCC=0.07 WHERE id='wb-2';
        UPDATE "flowpath-attributes" SET TopWdth=17,TopWdthCC=51,nCC=0.09 WHERE id='wb-3';
    """,
    )


@pytest.fixture
def compound(gpkg):
    _add_widths(gpkg)
    modify(
        gpkg,
        """
        ALTER TABLE "flowpath-attributes" ADD COLUMN Y REAL;
        UPDATE "flowpath-attributes" SET Y=(TopWdth-BtmWdth)/4;
    """,
    )
    return gpkg


def test_legacy_widths_without_depth_keep_rectangle(gpkg):
    assert load_network(gpkg).section is None
    _add_widths(gpkg)
    modify(gpkg, 'ALTER TABLE "flowpath-attributes" ADD COLUMN ChSlp REAL DEFAULT 2')
    assert load_network(gpkg).section is None


@pytest.mark.parametrize("side", [None, 0.5, 2.0])
def test_compound_depth_preserved_across_slope_conventions(compound, side):
    if side is not None:
        modify(
            compound,
            f'ALTER TABLE "flowpath-attributes" ADD COLUMN ChSlp REAL DEFAULT {side}',
        )
    net = load_network(compound)
    assert net.section == CompoundSection(
        (1, 1.5, 2), (8, 12, 17), (24, 36, 51), (0.06, 0.07, 0.09)
    )
    assert load_network(compound, outlet="wb-2").section == CompoundSection(
        (1.5,), (12,), (36,), (0.07,)
    )
    assert load_network(compound, outlet="nex-3").section.bankfull_depth_m == (1, 1.5)


def test_nearly_vertical_bank_keeps_source_depth(compound):
    modify(
        compound,
        """
        ALTER TABLE "flowpath-attributes" ADD COLUMN ChSlp REAL DEFAULT 2;
        UPDATE "flowpath-attributes" SET TopWdth=4.000024,ChSlp=0.000012 WHERE id='wb-1';
    """,
    )
    net = load_network(compound, outlet="wb-1")
    assert net.section.bankfull_depth_m == (1.0,)
    assert net.section.top_width_m == (4.000024,)


def test_incomplete_compound_schema(gpkg):
    modify(gpkg, 'ALTER TABLE "flowpath-attributes" ADD COLUMN Y REAL DEFAULT 1.5')
    with pytest.raises(ValueError, match="Missing TopWdth"):
        load_network(gpkg)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("Y=NULL", "bankfull_depth_m"),
        ("Y=0", "bankfull_depth_m"),
        ("nCC=-1", "floodplain_n"),
        ("TopWdth=BtmWdth", "top_width_m"),
        ("TopWdthCC=TopWdth-1", "floodplain_width_m"),
        ("ChSlp=0", "ChSlp"),
        ("ChSlp=NULL", "ChSlp"),
        ("ChSlp=3", "ChSlp"),
    ],
)
def test_invalid_compound_values(compound, mutation, error):
    modify(
        compound,
        f"""
        ALTER TABLE "flowpath-attributes" ADD COLUMN ChSlp REAL DEFAULT 2;
        UPDATE "flowpath-attributes" SET {mutation} WHERE id='wb-2';
    """,
    )
    with pytest.raises(ValueError, match=error):
        load_network(compound)
    assert load_network(compound, outlet="wb-1").section is not None


def test_compound_immutable_and_aligned_to_network(compound):
    net = load_network(compound)
    widths = [24, 36, 17]
    # Equality of top and total width represents no extra overbank width.
    section = replace(net.section, floodplain_width_m=widths)
    widths[0] = 99
    assert section.floodplain_width_m == (24, 36, 17)
    with pytest.raises(ValueError, match="floodplain_n"):
        replace(section, floodplain_n=[np.inf, 0.1, 0.2])
    with pytest.raises(ValueError, match="one top_width_m"):
        replace(section, top_width_m=(8, 12))
    with pytest.raises(ValueError, match="one row per reach"):
        replace(net, section=load_network(compound, outlet="wb-1").section)
    with pytest.raises(ValueError, match="top_width_m"):
        replace(net, width_m=(8, 6, 9))


def test_ngiab_mapping_and_provider_equivalence(gpkg, tmp_path):
    ids = load_network(gpkg).divide_ids
    canonical = load_attributes(gpkg, ids)
    assert list(canonical.index) == list(ids)
    np.testing.assert_allclose(canonical.values, [[510, 25], [320, 17], [215, 7]])
    # Placeholder HydroSHEDS and OWP exports use independent column names,
    # different row order, and local units. Both represent the same features.
    example = tmp_path / "hydrosheds.csv"
    example.write_text(
        "divide_id,local_slope,dem_cm\ncat-1,0.025,51000\ncat-3,0.007,21500\ncat-2,0.017,32000\n"
    )
    attrs = load_attributes(
        example,
        ids,
        {
            "slope_mean": {"column": "local_slope", "factor": 1000},
            "elev_mean": {"column": "dem_cm", "factor": 0.01},
        },
    )
    pd.testing.assert_frame_equal(attrs, canonical)
    modify(
        gpkg,
        """
        ALTER TABLE "divide-attributes" RENAME COLUMN elev_mean TO "mean.elevation";
        ALTER TABLE "divide-attributes" RENAME COLUMN slope_mean TO "mean.slope";
        UPDATE "divide-attributes" SET "mean.elevation"=15000, "mean.slope"=45;
    """,
    )
    subset = load_attributes(gpkg, ids[:1], NGIAB_V22)
    np.testing.assert_allclose(subset.values, [[150.0, 10.0]])


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("cat-a,300,2\ncat-a,300,2\n", "Duplicate"),
        ("cat-a,nan,2\n", "Invalid elev_mean"),
        ("cat-a,300,-1\n", "Invalid slope_mean"),
        ("cat-b,300,2\n", "Missing attributes"),
    ],
)
def test_bad_attributes(tmp_path, content, reason):
    path = tmp_path / "invalid.csv"
    path.write_text("divide_id,elev_mean,slope_mean\n" + content)
    with pytest.raises(ValueError, match=reason):
        load_attributes(path, ["cat-a"])


def test_conversion_units_must_be_explicit(tmp_path):
    csv = tmp_path / "attrs.csv"
    csv.write_text("divide_id,z,angle\n00003,-5,45\n")
    with pytest.raises(ValueError, match="Missing attribute columns"):
        load_attributes(csv, ["00003"])
    mapping = {"elev_mean": "z", "slope_mean": {"column": "angle", "degrees": True}}
    result = load_attributes(csv, ["00003"], mapping)
    np.testing.assert_allclose(result.values, [[-5, 1000]])
    csv.write_text("divide_id,z,angle\n00003,5,90\n")
    with pytest.raises(ValueError, match="slope_mean"):
        load_attributes(csv, ["00003"], mapping)


def test_same_ids_across_fabric_versions(gpkg, tmp_path):
    network = load_network(gpkg)
    attrs = write_example_gpkg(tmp_path / "separate.gpkg")
    check_divides(attrs, network)
    modify(attrs, "UPDATE divides SET areasqkm=5 WHERE divide_id='cat-1'")
    with pytest.raises(ValueError, match="mismatch for cat-1"):
        check_divides(attrs, network)
    modify(
        attrs, "UPDATE divides SET areasqkm=10,toid='nex-33' WHERE divide_id='cat-1'"
    )
    with pytest.raises(ValueError, match="mismatch for cat-1"):
        check_divides(attrs, network)
    modify(attrs, "DELETE FROM divides WHERE divide_id='cat-1'")
    with pytest.raises(ValueError, match="Missing divide"):
        check_divides(attrs, network)
    modify(attrs, "DROP TABLE divides")
    check_divides(attrs, network)
    check_divides(tmp_path / "attrs.csv", network)


@pytest.mark.parametrize("outlet", ["nex-3", "wb-3"])
def test_missing_tributary_channel_is_not_a_smaller_catchment(gpkg, outlet):
    # A weather or observation record may still refer to the full basin.
    modify(gpkg, "DELETE FROM flowpaths WHERE id='wb-2'")
    with pytest.raises(ValueError, match="Unrouted divides.*cat-2"):
        load_network(gpkg, outlet=outlet)
    # The sibling's channel is irrelevant for this explicitly smaller cut.
    assert load_network(gpkg, outlet="wb-1").divide_ids == ("cat-1",)


def test_missing_all_tributaries_uses_receiving_nexus_link(gpkg):
    modify(gpkg, "DELETE FROM flowpaths WHERE toid='nex-3'")
    with pytest.raises(ValueError, match="Unrouted divides"):
        load_network(gpkg, outlet="wb-3")


def test_secondary_lake_indicator_without_primary_id(gpkg):
    modify(
        gpkg,
        """
        ALTER TABLE "flowpath-attributes" ADD COLUMN waterbody_nex_id TEXT;
        UPDATE "flowpath-attributes" SET waterbody_nex_id='nex-lake' WHERE id='wb-2';
    """,
    )
    with pytest.raises(ValueError, match="Lake routing.*wb-2"):
        load_network(gpkg, outlet="wb-3")


@pytest.mark.parametrize(
    "change",
    [
        "ALTER TABLE divides RENAME TO original; CREATE VIEW divides AS SELECT divide_id,toid,areasqkm*2 AS areasqkm FROM original",
        "ALTER TABLE divides RENAME TO original; ALTER TABLE original RENAME TO DIVIDES; UPDATE divides SET areasqkm=123",
        "ALTER TABLE divides ADD COLUMN id TEXT; UPDATE divides SET id='wb-42'",
    ],
)
def test_external_fabric_checks_declared_identity_and_sqlite_aliases(
    gpkg, tmp_path, change
):
    net = load_network(gpkg)
    external = write_example_gpkg(tmp_path / "other.gpkg")
    modify(external, change)
    with pytest.raises(ValueError, match="Fabric mismatch"):
        check_divides(external, net)


def test_local_area_conflicts_can_cancel_at_the_outlet(gpkg):
    modify(
        gpkg,
        """
        ALTER TABLE flowpaths ADD COLUMN areasqkm REAL;
        ALTER TABLE flowpaths ADD COLUMN tot_drainage_areasqkm REAL;
        UPDATE flowpaths SET areasqkm=9 WHERE id='wb-1';
        UPDATE flowpaths SET areasqkm=21 WHERE id='wb-2';
        UPDATE flowpaths SET areasqkm=15,tot_drainage_areasqkm=45 WHERE id='wb-3';
    """,
    )
    with pytest.warns(
        UserWarning, match="Local area differs on 2 selected.*wb-1"
    ) as caught:
        net = load_network(gpkg, outlet="wb-3")
    assert len(caught) == 1
    assert net.area_km2 == (10, 20, 15)
    assert net.upstream_area_km2[-1] == 45
    modify(gpkg, "UPDATE flowpaths SET areasqkm=10.000001 WHERE id='wb-1'")
    # No warning for an unselected sibling or a difference below one ppm.
    assert load_network(gpkg, outlet="wb-1").area_km2 == (10,)
