"""Replay one representative divide per network with the upstream OWP BMI."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[3]
OWP = Path(os.environ["OWP_LSTM_ROOT"]).resolve()
sys.path[:0] = [str(OWP), str(ROOT / "scripts"), str(ROOT / "src")]

from lstm import bmi_lstm
from verify_training_response import panel

from neuralngen.distributed.data import new_regional_model


def simulate(folder, bundle, study, index):
    attributes = study.domain.attributes[index]
    net = study.domain.network
    settings = {
        "train_cfg_file": str(bundle),
        "area_sqkm": float(net.area_km2[index]),
        "elev_mean": float(attributes[0]),
        "slope_mean": float(attributes[1]),
        "time_step": "1 hour",
        "initial_state": "zero",
        "verbose": 0,
    }
    config = folder / "site.yml"
    YAML(typ="safe").dump(settings, config)
    component = bmi_lstm.bmi_LSTM()
    component.initialize(str(config))
    runoff = []
    flow = []
    try:
        for row in study.domain.forcing[index, : study.train.stop].numpy():
            component.set_value(
                "atmosphere_water__liquid_equivalent_precipitation_rate", row[:1]
            )
            component.set_value("land_surface_air__temperature", row[1:])
            component.update()
            runoff.append(
                1000
                * float(component.get_value_ptr("land_surface_water__runoff_depth")[0])
            )
            flow.append(
                float(
                    component.get_value_ptr("land_surface_water__runoff_volume_flux")[0]
                )
            )
    finally:
        component.finalize()
    runoff = np.asarray(runoff)
    np.testing.assert_allclose(
        flow, runoff * settings["area_sqkm"] / 3.6, rtol=1.0e-6, atol=1.0e-8
    )
    return runoff[study.train]


def check(stage):
    if OWP not in Path(bmi_lstm.__file__).resolve().parents:
        raise RuntimeError("Expected the installed OWP checkout")
    torch.set_num_threads(1)
    cases = {key: panel(Path("/data/ngen"), key)[0] for key in ("mixed", "coast")}
    model = new_regional_model([s for series in cases.values() for s in series])
    model.load_state_dict(
        torch.load(stage / "model.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    records = []
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        bundle = model.export_owp(folder / "bundle")
        for name, cases_on_clock in cases.items():
            with np.load(stage / f"{name}.npz") as data:
                layout = data["divide"].tolist()
                local = data["local"]
            for study in cases_on_clock:
                # Pick by drainage area, independent of simulated discharge.
                net = study.domain.network
                i = int(np.argmax(net.area_km2))
                key = net.divide_ids[i]
                y = local[layout.index(key)]
                q = simulate(folder, bundle, study, i)
                record = {
                    "panel": name,
                    "divide": key,
                    "hours": len(q),
                    "peak_mm_h": float(y.max()),
                    "max_error_mm_h": float(np.max(np.abs(q - y))),
                    "rms_error_mm_h": float(np.mean((q - y) ** 2) ** 0.5),
                    "difference_mm": float((q - y).sum()),
                    "digest": model.digest().hex(),
                }
                records.append(record)
                print(
                    key, record["max_error_mm_h"], record["difference_mm"], flush=True
                )
    return pd.DataFrame(records)


if __name__ == "__main__":
    check(Path(sys.argv[1])).to_csv(sys.argv[2], index=False)
