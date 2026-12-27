"""Frozen pass 162 direct response to alternate temperature and paired weather."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rain_sensitivity import BOUNDARY, END, check, summarize
from source_data import CAMELS, RUN, TMP, read_archive, series, table, write

from neuralngen.distributed.owp import OWPLSTM


def weather_choices(gauge, df):
    aorc = read_archive(
        CAMELS / f"hourly/aorc_hourly_2010_2024/{gauge}_2010_to_2024_agg_rounded.csv",
        "time",
        ["TMP_2maboveground"],
    )
    with np.load(TMP / f"{gauge}_references.npz") as forecasts:
        nldas_p = forecasts["nldas"][BOUNDARY:END]
        other_p = forecasts["other"][BOUNDARY:END]
    values = df.iloc[BOUNDARY:END]
    other_t = aorc.TMP_2maboveground.iloc[BOUNDARY:END]
    out = {
        "original": np.column_stack((values.p, values.t)),
        "aorc_temperature": np.column_stack((values.p, other_t)),
        "aorc_both": np.column_stack((other_p, other_t)),
    }
    if np.isfinite(nldas_p).all():
        nldas = read_archive(
            CAMELS / f"hourly/nldas_hourly/{gauge}_hourly_nldas.csv",
            "date",
            ["temperature"],
        )
        nldas_t = nldas.temperature.iloc[BOUNDARY:END] + 273.15
        out["nldas_temperature"] = np.column_stack((values.p, nldas_t))
        out["nldas_both"] = np.column_stack((nldas_p, nldas_t))
    for a in out.values():
        assert (
            np.isfinite(a).all()
            and a[:, 0].min() >= 0
            and a[:, 1].min() > 175
            and a[:, 1].max() < 350
        )
    return out


def station_rows(station, model, digest):
    choices = weather_choices(station.gauge, series(station.gauge))
    # A restart can reuse only a completed intervention with the same model,
    # station inputs, counterfactual weather and analysis code.
    key = hashlib.sha256((station.signature + digest).encode())
    for script in ("temperature_sensitivity.py", "rain_sensitivity.py", "decompose.py"):
        key.update(Path(__file__).with_name(script).read_bytes())
    for name, matrix in choices.items():
        key.update(name.encode())
        key.update(matrix.tobytes())
    target = TMP / f"temperature_{station.gauge}_{key.hexdigest()[:16]}.csv"
    if target.is_file():
        result = pd.read_csv(target, dtype={"gauge": str}, float_precision="round_trip")
        assert result.gauge.eq(station.gauge).all() and list(result.rain) == list(
            choices
        )
        return result.to_dict("records")
    rows = check(station, 3, model, digest, inputs=lambda *_: choices)
    staged = target.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(staged, index=False)
    staged.replace(target)
    return rows


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    model = (
        OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    digest = model.digest().hex()
    rows = []
    for station in table("sources.csv").itertuples():
        rows.extend(station_rows(station, model, digest))
        print(f"{time.monotonic() - start:.1f} s {station.gauge}", flush=True)
    raw = pd.DataFrame(rows)
    for name, d in [
        ("temperature_sensitivity", raw),
        ("temperature_summary", pd.DataFrame(summarize(raw))),
    ]:
        write(d.rename(columns={"rain": "forcing"}), name + ".csv")
    print(pd.DataFrame(summarize(raw)).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
