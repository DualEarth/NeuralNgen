"""A synthetic CAMELS fit and two nested spatial holdouts."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training
from neuralngen.distributed.data import Study, load_study
from neuralngen.distributed.fabric import write_example_gpkg
from neuralngen.distributed.owp import OWPLSTM


@pytest.fixture
def snow(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_owp_snow

    return score_owp_snow


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "CHUNK_HOURS", 7)
    fabric = write_example_gpkg(tmp_path / "snow.gpkg")
    with closing(sqlite3.connect(fabric)) as db, db:
        db.executescript("""
            INSERT INTO divides VALUES ('cat-4','tnx-4',8);
            INSERT INTO flowpaths VALUES ('wb-4','tnx-4','cat-4');
            INSERT INTO nexus VALUES ('tnx-4','wb-0');
            INSERT INTO "flowpath-attributes" VALUES ('wb-4',2000,4,0.003,0.04,NULL);
            INSERT INTO "divide-attributes" VALUES ('cat-4',1200,50);
            INSERT INTO divides VALUES ('cat-5','tnx-5',14);
            INSERT INTO flowpaths VALUES ('wb-5','tnx-5','cat-5');
            INSERT INTO nexus VALUES ('tnx-5','wb-0');
            INSERT INTO "flowpath-attributes" VALUES ('wb-5',3000,4,0.002,0.04,NULL);
            INSERT INTO "divide-attributes" VALUES ('cat-5',550,15);
            ALTER TABLE "flowpath-attributes" ADD COLUMN toid TEXT;
            ALTER TABLE "flowpath-attributes" ADD COLUMN gage TEXT;
            ALTER TABLE "flowpath-attributes" ADD COLUMN gage_nex_id TEXT;
            UPDATE "flowpath-attributes" SET toid=(SELECT f.toid FROM flowpaths f WHERE f.id="flowpath-attributes".id);
            UPDATE "flowpath-attributes" SET gage='0100000'||substr(id,4),gage_nex_id=toid;
        """)
    (tmp_path / "config.yml").write_text(
        "dataset: hourly_camels_us\ndata_dir: .\nforcings: aorc_hourly\n"
        "dynamic_inputs: [APCP_surface, TMP_2maboveground]\ntarget_variables: [QObs(mm/h)]\n"
    )
    hourly = tmp_path / "hourly" / "aorc_hourly"
    daily = tmp_path / "basin_mean_forcing" / "nldas"
    hourly.mkdir(parents=True)
    daily.mkdir(parents=True)
    clock = pd.date_range("2001-01-01", periods=15, freq="h")
    step = np.arange(14)
    plan = {"epochs": 1, "train": {}, "holdout": {}}
    for i in (1, 3, 4, 5):
        gauge = f"0100000{i}"
        pd.DataFrame(
            {
                "time": clock[:-1],
                "TMP_2maboveground": 270 + step,
                "APCP_surface": step % 2,
            }
        ).to_csv(hourly / f"{gauge}_weather.csv", index=False)
        pd.DataFrame({"date": clock[:-1], "QObs(mm/h)": step * 0.01}).drop(
            index=8
        ).to_csv(hourly.parent / f"{gauge}-usgs-hourly.csv", index=False)
        (daily / f"{gauge}_nldas_forcing_leap.txt").write_text("42\n74\n8000000\n")
        path = tmp_path / f"{gauge}.json"
        path.write_text(
            json.dumps(
                {
                    "fabric": fabric.name,
                    "outlet": f"wb-{i}",
                    "camels_hourly": {
                        "config": "config.yml",
                        "gauge_id": gauge,
                        "start": str(clock[0]),
                        "stop": str(clock[-1]),
                    },
                    "train_start": str(clock[2]),
                    "validation_start": str(clock[7]),
                    "test_start": str(clock[11]),
                }
            )
        )
        plan["train" if i >= 4 else "holdout"][gauge] = str(path)
    manifest = tmp_path / "plan.json"
    manifest.write_text(json.dumps(plan))
    run = tmp_path / "run"
    training.train([load_study(p) for p in plan["train"].values()], run, epochs=1)
    return manifest, run


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_frozen_nested_holdouts(snow, experiment, monkeypatch, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("Requires CUDA routing")
        pytest.importorskip("cuda.bindings")
    manifest, run = experiment
    monkeypatch.setattr(Study, "_training_depths", lambda *a: pytest.fail("Refit"))
    args = [str(manifest), str(run), "--device", device]
    snow.main(args)
    folder = run / "holdout"
    metrics = pd.read_csv(folder / "metrics.csv", dtype={"usgs_id": str})
    summary = pd.read_csv(folder / "summary.csv", index_col="period")
    assert summary.basins.to_dict() == {
        "full": 2,
        "train": 2,
        "validation": 2,
        "test": 2,
    }
    full = metrics[metrics.period == "full"]
    assert set(full.usgs_id) == {"01000001", "01000003"}
    assert list(full.valid) == [11, 11]
    assert list(metrics[metrics.period == "test"].hours) == [3, 3]
    assert summary.loc["full", "median_nse"] == pytest.approx(full.nse.median())
    record = snow._json(folder / "provenance.json")
    model = OWPLSTM.from_owp(run / record["best"]["config"])
    assert record["model_sha256"] == model.digest().hex()
    assert record["holdout_pairs_sharing_divides"] == [["01000003", "01000001"]]
    for gauge, case in snow._json(manifest)["holdout"].items():
        study = load_study(case)
        with torch.no_grad():
            direct = training.DistributedLSTM(model, study.domain).eval()(
                study.domain.forcing
            )
        actual = pd.read_csv(folder / f"{gauge}.csv")
        expected = study.gauge_discharge(direct.discharge_m3s)[0, 2:].numpy()
        np.testing.assert_allclose(actual.predicted_m3s, expected, atol=1e-7)
    with pytest.raises(FileExistsError):
        snow.main(args)


@pytest.mark.parametrize(
    "issue,match",
    [
        ("epoch", "incomplete"),
        ("checkpoint", "best validation"),
        ("leak", "disjoint"),
        ("mismatch", "Holdout station"),
        ("fit", "Training case"),
        ("network", "Spatial overlap"),
        ("dates", "calendar"),
    ],
)
def test_reject_before_prediction(snow, experiment, issue, match, monkeypatch):
    manifest, run = experiment
    plan = snow._json(manifest)
    target = Path(plan["holdout"]["01000001"])
    if issue == "epoch":
        plan["epochs"] = 2
    elif issue == "checkpoint":
        saved = torch.load(run / "latest.pt", weights_only=True)
        saved["best_model"]["output_std"] += 1
        torch.save(saved, run / "latest.pt")
    elif issue == "leak":
        plan["holdout"].update(plan["train"])
    elif issue == "mismatch":
        plan["holdout"]["01000001"] = plan["holdout"]["01000003"]
    elif issue == "fit":
        plan["train"]["01000004"] = str(target)
    elif issue == "network":
        # Alias the same drainage graph under a distinct USGS ID in a copy.
        fabric = target.parent / "snow.gpkg"
        other = target.parent / "other.gpkg"
        other.write_bytes(fabric.read_bytes())
        with closing(sqlite3.connect(other)) as db, db:
            db.execute('UPDATE "flowpath-attributes" SET gage=NULL WHERE id="wb-1"')
            db.execute(
                'UPDATE "flowpath-attributes" SET gage="01000001" WHERE id="wb-4"'
            )
        target.write_text(
            json.dumps(dict(snow._json(target), fabric=other.name, outlet="wb-4"))
        )
    elif issue == "dates":
        target.write_text(
            json.dumps(dict(snow._json(target), test_start="2001-01-01 12:00"))
        )
    manifest.write_text(json.dumps(plan))
    monkeypatch.setattr(
        snow, "_predict", lambda *a: pytest.fail("Premature prediction")
    )
    with pytest.raises(ValueError, match=match):
        snow.score(manifest, run, "cpu")
    assert not (run / "holdout").exists()
