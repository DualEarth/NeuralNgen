"""Exercise an expanded NGIAB fit and frozen scoring with three synthetic cases."""

import json

import pandas as pd
import pytest
import test_train_ngiab_regional as regional
import torch

from neuralngen.distributed import travel

small_run = regional.small_run
OLD, NEW, HELD = "01000001", "01000002", "01000003"
SPLIT = {"train": [OLD, NEW], "holdout": [HELD]}


@pytest.fixture
def expanded(small_run, tmp_path, monkeypatch):
    _, _, directory = small_run
    import ngiab_cases
    import train_ngiab_expanded as launcher

    data = tmp_path / "data"
    config = tmp_path / "configs"
    rows = pd.read_csv(ngiab_cases.REGISTRY, dtype=str).set_index("gauge")
    rows.loc[NEW, "role"] = "unassigned"
    for collection, registry, gauges in (
        ("regional", "ngiab_regional", [OLD, HELD]),
        ("regional_additional", "ngiab_additional", [NEW]),
    ):
        root = data / collection
        root.mkdir(parents=True)
        (config / registry).mkdir(parents=True)
        rows.loc[gauges].to_csv(config / registry / "stations.csv")
        manifest = {}
        for gauge in gauges:
            (tmp_path / gauge).rename(root / gauge)
            group = manifest.setdefault(rows.at[gauge, "role"], {})
            group[gauge] = str(root / gauge / "inputs/case.json")
        (root / "manifest.json").write_text(json.dumps(manifest))

    (config / "ngiab_regional_v2").mkdir()
    (config / "ngiab_regional_v2/split.json").write_text(json.dumps(SPLIT))
    monkeypatch.setattr(launcher, "CONFIG", config)
    for name in ("ORIGINAL", "ADDITIONAL", "RESERVE"):
        monkeypatch.setattr(launcher, name, 1)
    monkeypatch.setattr(ngiab_cases, "REGISTRY", config / "ngiab_regional/stations.csv")
    monkeypatch.setattr(ngiab_cases, "COUNTS", {"train": 1, "reserve": 1})
    return launcher, data, directory


def test_expanded_prepare_fit_score_restart(expanded, monkeypatch):
    launcher, data, directory = expanded
    import ngiab_cases
    import train_ngiab_regional

    reserve = data / "regional" / HELD / "observations.csv"
    additional = launcher.CONFIG / "ngiab_additional/stations.csv"
    source = additional.read_bytes()
    original = reserve.read_bytes()
    reserve.unlink()
    launcher.run(data, directory, device="cpu", prepare_only=True)
    assert ngiab_cases.REGISTRY == launcher.CONFIG / "ngiab_regional/stations.csv"
    assert ngiab_cases.COUNTS == {"train": 1, "reserve": 1}
    assert additional.read_bytes() == source
    assert json.loads(directory.with_suffix(".split.json").read_text()) == SPLIT
    cached = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    assert len(cached["travel"]) == 2 and not cached["passes"]
    reserve.write_bytes(original)
    monkeypatch.setattr(travel, "calibrate", lambda *a: pytest.fail("recalibrated"))
    result = launcher.run(data, directory, device="cpu")
    assert result.basins.eq(1).all()
    record = json.loads((directory / "holdout/provenance.json").read_text())
    assert {key: record[key] for key in SPLIT} == SPLIT
    inputs = directory.with_suffix(".inputs")
    assert str(inputs / "stations.csv") in record["input_sha256"]
    assert (
        str(data / "regional_additional" / NEW / "inputs/case.json")
        in record["input_sha256"]
    )
    monkeypatch.setattr(
        train_ngiab_regional, "train_regional", lambda *a, **kw: pytest.fail("refit")
    )
    pd.testing.assert_frame_equal(launcher.run(data, directory, device="cpu"), result)


@pytest.mark.parametrize("change", ["role", "path", "order"])
def test_reject_changed_collection_before_prepare(expanded, change):
    launcher, data, directory = expanded
    if change == "role":
        path = launcher.CONFIG / "ngiab_regional/stations.csv"
        path.write_text(path.read_text().replace("reserve", "train"))
    elif change == "path":
        path = data / "regional_additional/manifest.json"
        path.write_text(path.read_text().replace(f"/{NEW}/", f"/{HELD}/"))
    else:
        path = launcher.CONFIG / "ngiab_regional_v2/split.json"
        path.write_text(json.dumps({**SPLIT, "train": [NEW, OLD]}))
    with pytest.raises(ValueError, match="Station roles|expanded split"):
        launcher.run(data, directory, device="cpu", prepare_only=True)
    assert not (directory / "latest.pt").exists()


def test_reject_redirected_source_on_restart(expanded):
    launcher, data, directory = expanded
    launcher.run(data, directory, device="cpu", prepare_only=True)
    link = directory.with_suffix(".inputs") / NEW
    link.unlink()
    link.symlink_to(data / "regional" / HELD)
    with pytest.raises(ValueError, match="case link"):
        launcher.run(data, directory, device="cpu", prepare_only=True)
