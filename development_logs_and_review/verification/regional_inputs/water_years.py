"""Test how sensitively fitted and subsequent years respond to substituted rain."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from archives import TIMES
from decompose import REPLAY, aggregate, measure
from precision import file_matrix
from rain_sensitivity import runoff
from source_data import CLOCK, RUN, TMP, series, table, write
from storm_intervention import advance

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import _chunks

YEARS = (2010, 2011, 2012)


def summarize(data):
    rows = []
    for year, frame in data.groupby("wy"):
        base = frame[frame.rain == "original"].set_index("gauge")
        for label, group in frame.groupby("rain"):
            x = group.set_index("gauge").loc[base.index]
            assert len(x) == len(base) == 41
            np.testing.assert_array_equal(x.valid, base.valid)
            rows.append(
                {
                    "wy": year,
                    "rain": label,
                    "stations": len(x),
                    "valid": x.valid.sum(),
                    "median_nse": x.nse.median(),
                    "median_paired_d_nse": (x.nse - base.nse).median(),
                    "improved": (x.nse > base.nse).sum(),
                    "mean_nnse": (1 / (2 - x.nse)).mean(),
                    "median_weekly_nse": x.weekly_nse.median(),
                    "median_abs_bias": x.bias_pct.abs().median(),
                    "passed": ((x.nse >= 0.5) & (x.bias_pct.abs() <= 25)).sum(),
                    "median_ratio_rain": (x.mm / base.mm).median(),
                    "median_ratio_runoff": (x.pred_mm / base.pred_mm).median(),
                    "median_r": x.r.median(),
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def experiment(station, fields, model, digest):
    gauge = station.gauge
    key = hashlib.sha256((station.signature + digest).encode())
    key.update(fields.tobytes())
    for script in (
        "water_years.py",
        "precision.py",
        "rain_sensitivity.py",
        "storm_intervention.py",
        "decompose.py",
    ):
        key.update(Path(__file__).with_name(script).read_bytes())
    cache = TMP / f"water_years_{gauge}_{key.hexdigest()[:16]}.csv"
    if cache.is_file():
        return pd.read_csv(
            cache, dtype={"gauge": str}, float_precision="round_trip"
        ).to_dict("records")
    df = series(gauge)
    with np.load(REPLAY / f"e3/{gauge}_local.npz") as src:
        assert (
            src["digest"].item() == digest
            and src["signature"].item() == station.signature
            and src["gauge"].item() == gauge
            and (CLOCK == src["time"]).all()
        )
        x = torch.from_numpy(src["weather"])
        attrs = torch.from_numpy(src["attributes"])
        weights = torch.from_numpy(src["weights"])
        reference = src["direct"] * 3.6 / src["area"].item()
    yp = TIMES.year + (TIMES.month >= 10)
    years = CLOCK.year + (CLOCK.month >= 10)
    state = advance(model, x[years < YEARS[0]], attrs)
    rows = []
    for year in YEARS:
        idx = years == year
        assert (CLOCK[idx] == TIMES[yp == year]).all()
        originals = x[idx]
        y = df.depth.to_numpy()[idx]
        base = reference[idx]
        rain = {"original": fields[yp == year, 0], "nldas": fields[yp == year, 2]}
        if year >= 2011:
            rain["other_aorc"] = fields[yp == year, 4]
        # Every branch starts from the same unaltered state at 00 UTC on October 1.
        # Only original weather advances the state to the next water year.
        for name, p in rain.items():
            assert np.isfinite(p).all() and p.min() >= 0
            if name == "original":
                np.testing.assert_allclose(p, originals[:, 0].numpy())
                trajectory = []
                next_state = state
                for cut in _chunks(0, len(originals)):
                    xx = originals[cut].expand(len(attrs), -1, -1)
                    output, next_state = model(xx, attrs, next_state)
                    trajectory.append(weights @ output.double())
                pred = torch.cat(trajectory).numpy()
                np.testing.assert_allclose(pred, base, atol=5e-10, rtol=1e-8)
                pred = base
            else:
                xx = originals.clone()
                xx[:, 0] = torch.from_numpy(p)
                pred = runoff(model, xx, attrs, state, weights)
            r = measure(y, pred)
            weeks = aggregate(y, pred, 168)
            rows.append(
                {
                    "gauge": gauge,
                    "wy": year,
                    "rain": name,
                    "mm": p.sum(),
                    "hours": len(y),
                    "valid": r["valid"],
                    "pred_mm": pred.sum(),
                    "bias_pct": r["bias_pct"],
                    "nse": r["nse"],
                    "r": r["r"],
                    "rmse": r["rmse"],
                    "weekly_nse": weeks["nse_168h"],
                    "hourly_weekly_mask_nse": weeks["hourly_nse_kept_168h"],
                    "weeks": weeks["count_168h"],
                }
            )
        state = next_state
    temp = cache.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(cache)
    return rows


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    stations = table("sources.csv")
    raw = file_matrix(stations)
    model = (
        OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    digest = model.digest().hex()
    rows = []
    for i, station in enumerate(stations.itertuples()):
        rows.extend(experiment(station, raw[i], model, digest))
        print(f"{time.monotonic() - start:.1f} s {station.gauge}", flush=True)
    data = pd.DataFrame(rows)
    summary = summarize(data)
    write(data, "water_years.csv")
    write(summary, "water_year_summary.csv")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
