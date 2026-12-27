"""Check hourly OWP BMI continuity against a batched regional replay."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from inventory import CACHE, FIT, HERE, LABELS, N_FIT, PILOT, ROOT, WARM, frozen, panels
from lstm import bmi_lstm
from ruamel.yaml import YAML

from neuralngen.distributed import training as tr


def run_bmi(temp, config, area, attrs, forcing, boundaries):
    setup = {
        "train_cfg_file": str(config),
        "area_sqkm": float(area),
        "elev_mean": float(attrs[0]),
        "slope_mean": float(attrs[1]),
        "time_step": "1 hour",
        "initial_state": "zero",
        "verbose": 0,
    }
    path = Path(temp) / "row.yml"
    YAML(typ="safe").dump(setup, path)
    component = bmi_lstm.bmi_LSTM()
    component.initialize(str(path))
    (member,) = component.ensemble_members
    q, flux = [], []
    states = {}
    try:
        for i, row in enumerate(forcing.numpy(), 1):
            component.set_value(
                "atmosphere_water__liquid_equivalent_precipitation_rate", row[:1]
            )
            component.set_value("land_surface_air__temperature", row[1:])
            component.update()
            q.append(
                1000
                * float(component.get_value_ptr("land_surface_water__runoff_depth")[0])
            )
            flux.append(
                float(
                    component.get_value_ptr("land_surface_water__runoff_volume_flux")[0]
                )
            )
            if i in boundaries:
                states[i] = torch.stack(
                    [member.h_t.clone(), member.c_t.clone()]
                ).flatten(1)
        assert component.get_current_time() == len(q) * 3600
    finally:
        component.finalize()
    q = np.array(q)
    np.testing.assert_allclose(flux, q * area / 3.6, rtol=1e-6, atol=1e-8)
    return q, states


@torch.no_grad()
def evaluate(model, epoch, row, tmp):
    ident = row["gauge"]
    with np.load(ROOT / f"runs/regional_v11/e{epoch}/{ident}_local.npz") as source:
        assert source["digest"].item() == model.digest().hex()
        assert source["signature"].item() == row["signature"]
        assert source["divide"].tolist() == row["divide"]
        np.testing.assert_array_equal(source["weights"], row["weights"].numpy())
        i = int(row["weights"].argmax())
        area = float(source["area"]) * float(row["weights"][i])
        archive = source["local"][i].copy().astype(float)
    return compare(
        model,
        tmp,
        FIT / f"epoch-{epoch:03d}/config.yml",
        LABELS[epoch],
        row,
        area,
        WARM,
        WARM + N_FIT,
        archive,
    )


@torch.no_grad()
def compare(model, tmp, config, count, row, area, warmup, split, archive=None):
    # Same forcing, attributes, divide rows and hourly order as source archive.
    ident = row["gauge"]
    i = int(row["weights"].argmax())
    a = row["attributes"]
    weather = row["weather"]
    y, states = [], {}
    state = None
    for start, stop in ((0, split), (split, len(weather))):
        for cut in tr._chunks(start, stop):
            x = weather[cut][None].expand(len(a), -1, -1)
            runoff, state = model(x, a, state)
            y.append(runoff[i])
            states[cut.stop] = torch.stack([h[0, i] for h in state])
    y = torch.cat(y).numpy().astype(float)
    if archive is not None:
        np.testing.assert_array_equal(y, archive)
    z, bmi_state = run_bmi(tmp, config, area, a[i], weather, states)
    assert states.keys() == bmi_state.keys()
    np.testing.assert_allclose(z, y, rtol=2e-4, atol=5e-5)
    rows = []
    for name, start, stop in (
        ("spinup", 0, warmup),
        ("fit", warmup, split),
        ("validation", split, len(weather)),
    ):
        if start == stop:
            continue
        diff = z[start:stop] - y[start:stop]
        boundaries = [h for h in states if start < h <= stop]
        error = torch.stack([states[h] - bmi_state[h] for h in boundaries])
        rms = torch.sqrt(torch.mean(error.double() ** 2, dim=(0, 2)))
        rows.append(
            {
                "gauge": ident,
                "pass_count": count,
                "divide": row["divide"][i],
                "period": name,
                "hours": stop - start,
                "state_checks": len(boundaries),
                "peak_mm_h": y[start:stop].max(),
                "total_mm": y[start:stop].sum(),
                "rms_mm_h": np.sqrt(np.mean(diff**2)),
                "max_abs_mm_h": np.abs(diff).max(),
                "drift_mm": diff.sum(),
                "hidden_rms": float(rms[0]),
                "cell_rms": float(rms[1]),
            }
        )
    return pd.DataFrame(rows)


def main(epochs):
    assert (
        Path(os.environ["OWP_LSTM_ROOT"]).resolve()
        in Path(bmi_lstm.__file__).resolve().parents
    )
    torch.set_num_threads(1)
    out = CACHE / "bmi"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for epoch in epochs:
            model = frozen(epoch)
            for row in panels(PILOT):
                dest = out / f"{epoch}-{row['gauge']}.csv"
                if dest.exists():
                    continue
                data = evaluate(model, epoch, row, tmp)
                data.to_csv(dest, index=False)
                print(
                    epoch,
                    row["gauge"],
                    data.max_abs_mm_h.max(),
                    data.rms_mm_h.max(),
                    data.cell_rms.max(),
                    flush=True,
                )
    records = pd.concat(
        pd.read_csv(p, dtype={"gauge": str}) for p in sorted(out.glob("*.csv"))
    )
    assert np.isfinite(records.select_dtypes("number").to_numpy()).all()
    records.to_csv(HERE / "hourly_bmi.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", nargs="+", type=int, default=[3, 1, 2])
    main(parser.parse_args().epochs)
