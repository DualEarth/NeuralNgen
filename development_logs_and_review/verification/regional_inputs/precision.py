"""Check rainfall precision, uniform runs and the wider local NetCDF inventory."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from archives import CDF, TIMES, normalized
from decompose import REPLAY, measure
from netCDF4 import Dataset
from rain_sensitivity import BOUNDARY, END, runoff
from source_data import RUN, TMP, TRAIN, VALIDATION, series, table, write
from storm_intervention import advance

from neuralngen.distributed.owp import OWPLSTM


def file_matrix(stations):
    with np.load(TMP / "archive_matrix.npz") as data:
        assert data["gauges"].tolist() == stations.gauge.tolist()
        raw = data["values"]
    with Dataset(CDF) as nc:
        nc.set_auto_maskandscale(False)
        rainfall = nc.variables["total_precipitation"]
        obs = nc.variables["qobs_mm_per_hour"]
        ids = nc.variables["basin"][:].tolist()
        ti = nc.variables["date"]
        date0 = pd.Timestamp(ti.units.removeprefix("hours since "))
        idx = int((TRAIN - date0) / pd.Timedelta(hours=1))
        cut = slice(idx, idx + len(TIMES))
        assert (date0 + pd.to_timedelta(ti[cut], unit="h")).equals(TIMES)
        quality = []
        for i, s in enumerate(stations.itertuples()):
            j = ids.index(s.gauge)
            p = rainfall[j, cut].astype(float)
            y = obs[j, cut].astype(float)
            y[y < 0] = np.nan
            source = series(s.gauge).loc[TRAIN:, "obs"].to_numpy() * 3.6 / s.header_km2
            known = np.isfinite(y) & np.isfinite(source)
            missing = np.isnan(raw[i, :, 2]).all()
            if not missing:
                np.testing.assert_array_equal(
                    raw[i, :, 2].astype(np.float32), p.astype(np.float32)
                )
            elif np.isfinite(p).all() and p.min() >= 0:
                raw[i, :, 2] = p
            quality.append(
                {
                    "gauge": s.gauge,
                    "csv_present": not missing,
                    "precip_finite": np.isfinite(p).sum(),
                    "negative": (p < 0).sum(),
                    "paired_flow": known.sum(),
                    "q_mask_diff": np.count_nonzero(
                        np.isfinite(source) != np.isfinite(y)
                    ),
                    "max_q_error_mmh": np.max(abs(y[known] - source[known]))
                    if known.any()
                    else np.nan,
                }
            )
    write(quality, "netcdf_inventory.csv")
    return raw


def spells(p, t):
    edge = np.r_[0, np.where(np.diff(p) != 0)[0] + 1, len(p)]
    length = np.diff(edge)
    use = (length >= 12) & (p[edge[:-1]] > 0)
    x = np.column_stack((p, t)).reshape(-1, 48)
    return {
        "wet_runs_12h": use.sum(),
        "wet_hours_uniform": length[use].sum(),
        "wet_uniform_mm": np.sum(length[use] * p[edge[:-1][use]]),
        "repeated_complete_days": len(x) - len(np.unique(x, axis=0)),
    }


def distribution(stations, raw):
    rows = []
    for year in range(2009, 2013):
        mask = (TIMES.year == year) & (TIMES.month <= 9)
        aorc = raw[:, mask, 0]
        nldas = raw[:, mask, 2]
        temp = raw[:, mask, 1]
        with np.errstate(invalid="ignore"):
            corr = normalized(nldas) @ normalized(aorc).T
        for i, gauge in enumerate(stations.gauge):
            p, n = aorc[i], nldas[i]
            row = {"gauge": gauge, "year": year, "hours": len(p), **spells(p, temp[i])}
            for label, values in [("aorc", p), ("nldas", n)]:
                if not np.isfinite(values).all():
                    continue
                row.update(
                    {
                        f"{label}_mm": values.sum(),
                        f"{label}_sd": values.std(),
                        f"{label}_wet_pct": 100 * np.mean(values > 0),
                        f"{label}_wet_01_pct": 100 * np.mean(values >= 0.1),
                        f"{label}_tiny_volume_pct": 100
                        * values[values < 0.05].sum()
                        / values.sum(),
                        f"{label}_gt5_pct": 100
                        * values[values > 5].sum()
                        / values.sum(),
                        f"{label}_max_24h": pd.Series(values).rolling(24).sum().max(),
                    }
                )
            if np.isfinite(n).all():
                row.update(
                    {
                        "nldas_rounded_mm": np.round(n, 1).sum(),
                        "r": corr[i, i],
                        "rank": 1 + int((corr[i] > corr[i, i]).sum()),
                        "zero_lag_24h": np.corrcoef(
                            p.reshape(-1, 24).sum(axis=1), n.reshape(-1, 24).sum(axis=1)
                        )[0, 1],
                    }
                )
            rows.append(row)
    write(rows, "same_season_weather.csv")


@torch.no_grad()
def trial(station, rain, model, digest):
    gauge = station.gauge
    m = rain[TIMES >= VALIDATION][:-1]
    if not np.isfinite(m).all() or (m < 0).any():
        return []
    key = hashlib.sha256((station.signature + digest).encode())
    key.update(m.tobytes())
    key.update(Path(__file__).read_bytes())
    path = TMP / f"precision_{gauge}_{key.hexdigest()[:16]}.csv"
    if path.is_file():
        return pd.read_csv(path, dtype={"gauge": str}).to_dict("records")
    df = series(gauge)
    val = df.iloc[BOUNDARY:END]
    with np.load(REPLAY / f"e3/{gauge}_local.npz") as src:
        assert (
            src["digest"].item() == digest
            and src["signature"].item() == station.signature
        )
        x = torch.from_numpy(src["weather"])
        attrs = torch.from_numpy(src["attributes"])
        w = torch.from_numpy(src["weights"])
        reference = src["direct"][BOUNDARY:END] * 3.6 / src["area"].item()
    state = advance(model, x[:BOUNDARY], attrs)
    rows = []
    for label, p in [
        ("original", val.p.to_numpy()),
        ("nldas", m),
        ("nldas_rounded", np.round(m, 1)),
    ]:
        weather = x[BOUNDARY:END].clone()
        weather[:, 0] = torch.from_numpy(p)
        sim = (
            reference
            if label == "original"
            else runoff(model, weather, attrs, state, w)
        )
        z = measure(val.depth.to_numpy(), sim)
        rows.append(
            {
                "gauge": gauge,
                "rain": label,
                "mm": p.sum(),
                "wet_pct": 100 * np.mean(p > 0),
                "nse": z["nse"],
                "abs_bias": abs(z["bias_pct"]),
                "bias": z["bias_pct"],
                "r": z["r"],
                "pred_mm": sim.sum(),
                "qualified": int(z["nse"] >= 0.5 and abs(z["bias_pct"]) <= 25),
            }
        )
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)
    return rows


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    stations = table("sources.csv")
    raw = file_matrix(stations)
    distribution(stations, raw)
    model = (
        OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    digest = model.digest().hex()
    rows = []
    for i, station in enumerate(stations.itertuples()):
        rows.extend(trial(station, raw[i, :, 2], model, digest))
        print(f"{time.monotonic() - start:.1f} s {station.gauge}", flush=True)
    d = pd.DataFrame(rows)
    ref = (
        pd.read_csv(TMP / "rain_progress.csv", dtype={"gauge": str})
        .query("pass_count==162 & rain=='nldas'")
        .set_index("gauge")
    )
    hourly = d.query("rain=='nldas'").set_index("gauge").loc[ref.index]
    assert len(hourly) == 37
    np.testing.assert_allclose(hourly.nse, ref.nse, atol=1e-9, rtol=1e-9)
    write(d, "precision.csv")
    for key, frame in [("all", d), ("matched", d[d.gauge.isin(ref.index)])]:
        print(
            key,
            frame.groupby("rain").agg(
                stations=("gauge", "size"),
                nse=("nse", "median"),
                median_abs_bias=("abs_bias", "median"),
                passed=("qualified", "sum"),
                wet_pct=("wet_pct", "median"),
            ),
        )


if __name__ == "__main__":
    main()
