"""Offline checks for the filesystem inventory and case publication markers."""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def inventory(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ngen_inventory

    return ngen_inventory


def put(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{}")
    return path


def test_cases_and_categories(inventory, tmp_path):
    root = tmp_path / "ngen"
    site = root / "regional/01123456"
    for name in ("case.json", "01123456.gpkg", "forcings.nc", "aorc_hour_ending.nc"):
        put(site / "inputs" / name)
    put(site / "observations.csv")
    put(site / "raw_usgs/response.json.gz")
    put(site.parent / "aorc/2019.zarr/.zmetadata")
    put(site.parent / "01000000/observations.csv")
    put(site.parent / "01000000/tmpabc/inputs/case.json")
    put(root / "carmel/inputs/case.json")
    put(root / "arroyo_seco/inputs/case.json")
    put(root / "coastal/11111500/inputs/case.json")
    put(root / "owp_snow/09999999/case.json")
    put(root / "owp_snow/01123456/network.sqlite")
    rows = {group: value for _, group, value in inventory.inventory([root])}
    assert rows["regional"]["cases"] == 1
    assert rows["TOTAL"]["cases"] == 5
    assert rows["regional"]["forcings"] == sum(
        f.stat().st_blocks * 512 for f in (site / "inputs").glob("*.nc")
    )
    assert (
        rows["regional"]["fabric"]
        == (site / "inputs/01123456.gpkg").stat().st_blocks * 512
    )
    assert {"aorc_cache", "observations", "other"} <= rows["regional"].keys()
    for counts in rows.values():
        assert counts["allocated"] == sum(counts[k] for k in inventory.CATEGORIES)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("du"),
    reason="GNU du comparison on Linux",
)
def test_matches_du_with_sparse_and_linked_files(inventory, tmp_path):
    a, b = tmp_path / "ngen", tmp_path / "hourly"
    original = put(a / "aorc/chunk")
    b.mkdir()
    os.link(original, b / "link")
    os.link(original, original.parent / "duplicate")
    (b / "external").symlink_to(a, target_is_directory=True)
    (a / "cycle").symlink_to(a, target_is_directory=True)
    (a / "dangling").symlink_to(tmp_path / "missing")
    with (b / "usgs-streamflow-nldas_hourly.nc").open("wb") as f:
        f.truncate(1 << 25)
    raw = subprocess.check_output(["du", "-B1", "-s", a, b], text=True)
    expected = [int(line.split()[0]) for line in raw.splitlines()]
    actual = [
        row["allocated"]
        for _, key, row in inventory.inventory([a, b])
        if key == "TOTAL"
    ]
    assert actual == [*expected, sum(expected)]


def test_csv_and_markdown(inventory, tmp_path, capsys):
    put(tmp_path / "nldas_hourly/record.csv")
    put(tmp_path / "usgs_streamflow/observed.csv")
    inventory.main(["--csv", str(tmp_path)])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert rows[-1]["root"] == "All roots"
    assert rows[-1]["allocated_bytes"] == str(
        sum(int(row["allocated_bytes"]) for row in rows if row["subtree"] != "TOTAL")
    )
    assert int(rows[-1]["archive_bytes"]) == int(rows[1]["allocated_bytes"])
    assert int(rows[-1]["observations_bytes"]) == int(rows[2]["allocated_bytes"])
    inventory.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "GiB" in out and "| All roots | TOTAL | 0 |" in out


def test_missing_root_fails_instead_of_reporting_partial_total(
    inventory, tmp_path, capsys
):
    with pytest.raises(FileNotFoundError):
        inventory.main([str(tmp_path), str(tmp_path / "missing")])
    assert not capsys.readouterr().out
