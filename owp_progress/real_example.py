"""Write one full hourly Hoh River record for checking the OWP BMI."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from neuralngen.distributed.data import load_domain
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import _chunks

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "model"
DIVIDE = "cat-3050097"


@torch.no_grad()
def example():
    torch.set_num_threads(1)
    model = OWPLSTM.from_owp(FOLDER / "config.yml")
    domain = load_domain("/data/ngen/regional/12041200/inputs/case.json")
    idx = domain.network.divide_ids.index(DIVIDE)
    values = list(domain.records())[idx]
    assert values["divide_id"] == DIVIDE
    static = domain.attributes[idx : idx + 1]
    weather = domain.forcing[idx : idx + 1]
    state = None
    outputs = []
    for w in _chunks(0, len(domain.times)):
        q, state = model(weather[:, w], static, state)
        outputs.append(q[0].double().numpy())
    runoff = np.concatenate(outputs)
    area = float(values["area_sqkm"])
    data = pd.DataFrame(
        {
            "time_utc": domain.times,
            "APCP_surface": weather[0, :, 0].numpy(),
            "TMP_2maboveground": weather[0, :, 1].numpy(),
            "local_runoff_mm_h": runoff,
            "lateral_m3_s": runoff * area / 3.6,
        }
    )
    period = data.time_utc >= "2023-10-01"
    maps = pd.read_csv(HERE / "results/catchment_maps.csv").set_index("divide_id")
    np.testing.assert_allclose(
        data.loc[period, "local_runoff_mm_h"].sum(),
        maps.at[DIVIDE, "local_runoff_mm"],
        rtol=1e-6,
    )
    data.to_csv(
        FOLDER / "hoh_hourly.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    cfg = {
        "basin_id": DIVIDE,
        "area_sqkm": area,
        "elev_mean": float(values["elev_mean"]),
        "slope_mean": float(values["slope_mean"]),
        "time_step": "1 hour",
        "initial_state": "zero",
        "train_cfg_file": ["config.yml"],
        "verbose": 0,
    }
    (FOLDER / "example_hoh.yml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(DIVIDE, len(data), data.time_utc.min(), data.time_utc.max())


if __name__ == "__main__":
    example()
