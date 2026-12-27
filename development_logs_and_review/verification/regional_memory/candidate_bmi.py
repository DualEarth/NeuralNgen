"""Compare an eight-source decade pilot with the upstream OWP BMI, hour by hour."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from hourly_bmi import compare
from inventory import CACHE, PILOT, ROOT, SOURCE
from lstm import bmi_lstm

from neuralngen.distributed.owp import OWPLSTM

REPLAY = ROOT / "runs/regional_v11"
CLOCK = pd.date_range("2000-10-01", "2012-10-01", freq="h", inclusive="left")
WARM = CLOCK.get_loc(pd.Timestamp("2001-10-01"))
SPLIT = CLOCK.get_loc(pd.Timestamp("2011-10-01"))


def bundle(path, tmp):
    if path.suffix in {".yaml", ".yml"}:
        model = OWPLSTM.from_owp(path).requires_grad_(False)
        count = None
        handoff = path.parent.parent / "handoff.json"
        if handoff.is_file():
            record = json.loads(handoff.read_text())
            if model.source_epoch == record["selected_epoch"]:
                assert model.digest().hex() == record["model_sha256"]
                count = record["pass_count"]
        return model, path, count
    # A pilot pass contains the four training scaler tensors and network parameters.
    s = torch.load(path, weights_only=True, map_location="cpu")
    model = OWPLSTM(
        s["input_mean"],
        s["input_std"],
        s["output_mean"],
        s["output_std"],
        hidden_size=s["network.lstm.weight_hh_l0"].size(1),
    )
    model.load_state_dict(s, strict=True)
    config = model.eval().export_owp(Path(tmp) / "bundle")
    assert OWPLSTM.from_owp(config).digest() == model.digest()
    number = re.fullmatch(r"pass([0-9]+)", path.stem)
    return model, config, int(number.group(1)) if number else None


def station(gauge, hours):
    # Only historical weather and time are consumed. No flow observations enter.
    with np.load(REPLAY / f"history/{gauge}.npz") as full:
        assert full["gauge"].item() == gauge
        pd.testing.assert_index_equal(pd.DatetimeIndex(full["time"]), CLOCK)
        x = torch.from_numpy(full["weather"][:hours]).double()
    with np.load(REPLAY / f"e3/{gauge}_local.npz") as network:
        assert network["gauge"].item() == gauge
        a = torch.from_numpy(network["attributes"]).double()
        w = torch.from_numpy(network["weights"]).double()
        ids = network["divide"].tolist()
        area = float(network["area"]) * float(w.max())
    assert area > 0 and len(ids) == len(w) == len(a)
    assert x.shape == (hours, 2) and x.isfinite().all() and a.isfinite().all()
    return {
        "gauge": gauge,
        "weather": x,
        "attributes": a,
        "weights": w,
        "divide": ids,
    }, area


def audit(path, smoke):
    assert (
        Path(os.environ["OWP_LSTM_ROOT"]).resolve()
        in Path(bmi_lstm.__file__).resolve().parents
    )
    manifest = json.loads(SOURCE.read_text())
    assert set(PILOT) <= manifest["train"].keys() and not set(PILOT).intersection(
        manifest["holdout"]
    )
    torch.set_num_threads(1)
    hours = 336 if smoke else len(CLOCK)
    CACHE.mkdir(exist_ok=True, parents=True)
    records = []
    with TemporaryDirectory(dir=CACHE) as tmp:
        model, config, count = bundle(path.resolve(), tmp)
        digest = model.digest().hex()
        print("Model", digest, "hours per site", hours, flush=True)
        dest = CACHE / "candidate_bmi" / digest / ("smoke" if smoke else "decade")
        dest.mkdir(parents=True, exist_ok=True)
        for ident in PILOT:
            row, area = station(ident, hours)
            frame = compare(
                model,
                tmp,
                config,
                count,
                row,
                area,
                min(WARM, hours),
                min(SPLIT, hours),
            )
            assert (
                frame.hours.sum() == hours
                and np.isfinite(
                    frame.drop(columns="pass_count").select_dtypes("number").values
                ).all()
            )
            frame["digest"] = digest
            frame["archive_start"] = CLOCK[0]
            frame["archive_last_hour"] = CLOCK[hours - 1]
            frame.to_csv(dest / f"{ident}.csv", index=False)
            print(
                ident,
                row["divide"][int(row["weights"].argmax())],
                "max mm/h",
                frame.max_abs_mm_h.max(),
                "RMS mm/h",
                frame.rms_mm_h.max(),
                flush=True,
            )
            records.append(frame)
    result = pd.concat(records, ignore_index=True)
    assert result.hours.sum() == len(PILOT) * hours
    result.to_csv(dest / "hourly_bmi.csv", index=False, float_format="%.10g")
    print("Results", dest / "hourly_bmi.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidate", type=Path, help="Pilot pass*.pt state dict or exported config.yml"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Check the first 336 hours of each source"
    )
    args = parser.parse_args()
    audit(args.candidate, args.smoke)
