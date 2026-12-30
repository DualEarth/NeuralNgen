"""Rebuild the OWP report tables and divide runoff from the completed v2 experiment."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.data import load_domain
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import _chunks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "runs/ngiab_regional_v2"
HOLD = RUN / "holdout"
DATA = HERE / "results"
SITES = ("12041200", "02027000", "06224000")
CLOCK = pd.date_range("2018-09-01", "2024-06-01", inclusive="left", freq="h")
TEST = CLOCK >= pd.Timestamp("2023-10-01")


def read(path):
    return json.loads(path.read_text())


def check_archive():
    record = read(HOLD / "provenance.json")
    for key, base in (("input_sha256", ROOT), ("output_sha256", HOLD)):
        for name, expected in record[key].items():
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed archive file: {name}")
    assert read(RUN.with_suffix(".split.json")) == {
        k: record[k] for k in ("train", "holdout")
    }
    assert len(record["train"]) == 90 and len(record["holdout"]) == 20
    assert not set(record["train"]) & set(record["holdout"])
    assert read(RUN / "handoff.json")["pass_count"] == 14
    model = OWPLSTM.from_owp(RUN / record["best"]["config"])
    assert model.digest().hex() == record["model_sha256"]
    assert model.fit_signature == record["fit_signature"]
    return model, record


def stations(record):
    frames = []
    for source in ("ngiab_regional", "ngiab_additional"):
        frames.append(
            pd.read_csv(
                ROOT / "configs" / source / "stations.csv",
                dtype={"gauge": str, "huc_02": str},
            )
        )
    sites = pd.concat(frames).set_index("gauge", verify_integrity=True)
    assert set(sites.index) == set(record["train"] + record["holdout"])
    sites = sites.loc[record["train"] + record["holdout"]].copy()
    sites["role"] = ["training"] * 90 + ["held_out"] * 20
    assert (
        sites.iloc[:90].divides.sum() == 6233 and sites.iloc[90:].divides.sum() == 951
    )
    cols = [
        "name",
        "state",
        "role",
        "outlet",
        "divides",
        "area_km2",
        "latitude",
        "longitude",
    ]
    sites[cols].to_csv(DATA / "stations.csv", float_format="%.9g")
    return sites


def check_scores(record):
    reference = pd.read_csv(HOLD / "metrics.csv", dtype={"usgs_id": str}).set_index(
        ["usgs_id", "period"], verify_integrity=True
    )
    rows, traces = [], []
    for gauge in record["holdout"]:
        d = pd.read_csv(HOLD / f"{gauge}.csv", parse_dates=["time"])
        assert pd.DatetimeIndex(d.time).equals(CLOCK[720:])
        assert (d.phase == "test").equals(d.time >= "2023-10-01")
        if gauge in SITES:
            test = d.loc[d.phase == "test", ["time", "observed_m3s", "predicted_m3s"]]
            traces.append(test.assign(gauge=gauge))
        for period in ("full", "train", "validation", "test"):
            sub = d if period == "full" else d.loc[d.phase == period]
            pairs = sub.dropna(subset=["observed_m3s"])
            y, q = pairs.observed_m3s, pairs.predicted_m3s
            assert np.isfinite(sub.predicted_m3s).all()
            nse = 1 - ((q - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            bias = 100 * (q.sum() / y.sum() - 1)
            rmse = np.sqrt(((q - y) ** 2).mean())
            r = reference.loc[(gauge, period)]
            np.testing.assert_allclose(
                [len(y), nse, bias, rmse, y.max(), q.max()],
                [
                    r.valid,
                    r.nse,
                    r.volume_bias_pct,
                    r.rmse_m3s,
                    r.observed_peak_m3s,
                    r.predicted_peak_m3s,
                ],
                atol=1e-10,
                rtol=1e-10,
            )
            rows.append(
                {
                    "gauge": gauge,
                    "period": period,
                    "hours": len(sub),
                    "paired_hours": len(y),
                    "nse": nse,
                    "rmse_m3s": rmse,
                    "volume_bias_pct": bias,
                    "observed_max_m3s": y.max(),
                    "simulated_max_m3s": q.max(),
                    "passed": bool(nse >= 0.5 and abs(bias) <= 25),
                }
            )
    tab = pd.DataFrame(rows)
    summary = (
        tab.assign(abs_bias=tab.volume_bias_pct.abs())
        .groupby("period")
        .agg(
            median_nse=("nse", "median"),
            median_abs_bias_pct=("abs_bias", "median"),
            passed=("passed", "sum"),
        )
    )
    ref = pd.read_csv(HOLD / "summary.csv", index_col=0)
    np.testing.assert_allclose(
        summary, ref.loc[summary.index, summary.columns], atol=1e-10
    )
    tab.to_csv(DATA / "gauge_scores.csv", index=False, float_format="%.10g")
    pd.concat(traces).rename(columns={"time": "time_utc"}).to_csv(
        DATA / "hydrographs.csv", index=False, float_format="%.12g"
    )
    scores = tab.query("period == 'test'").set_index("gauge")
    print(
        "Verified metrics for",
        len(tab),
        "gauge periods and",
        scores.paired_hours.sum(),
        "test pairs",
    )
    assert scores.nse.sort_values().index[[14, 9, 5]].tolist() == list(SITES)
    print(
        "NSE/volume/both",
        scores.nse.ge(0.5).sum(),
        scores.volume_bias_pct.abs().le(25).sum(),
        scores.passed.sum(),
    )
    print(
        "Lower simulated maximum",
        (scores.simulated_max_m3s < scores.observed_max_m3s).sum(),
    )
    print(
        "Median maximum ratio",
        (scores.simulated_max_m3s / scores.observed_max_m3s).median(),
    )


@torch.no_grad()
def predict(model, case, gauge, site):
    domain = load_domain(case)
    assert domain.times.equals(CLOCK)
    assert len(domain.network) == site.divides
    assert np.isclose(sum(domain.network.area_km2), site.area_km2)
    state = None
    totals = torch.zeros(site.divides, dtype=torch.double)
    for w in _chunks(0, len(CLOCK)):
        q, state = model(domain.forcing[:, w], domain.attributes, state)
        assert torch.isfinite(q).all() and (q >= 0).all()
        if TEST[w].any():
            totals += q[:, TEST[w]].double().sum(dim=1)
    result = pd.DataFrame(domain.records())
    result.insert(0, "gauge", gauge)
    result["precip_mm"] = domain.forcing[:, TEST, 0].double().sum(dim=1).numpy()
    result["local_runoff_mm"] = totals.numpy()
    assert result.divide_id.tolist() == list(domain.network.divide_ids)
    print(
        gauge,
        len(result),
        "area",
        result.area_sqkm.sum(),
        "above training",
        (result.elev_mean > 2931.7733177309456).sum(),
    )
    for field in ["elev_mean", "slope_mean", "precip_mm", "local_runoff_mm"]:
        print(
            field,
            result[field].min(),
            np.average(result[field], weights=result.area_sqkm),
            result[field].max(),
        )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    DATA.mkdir(parents=True, exist_ok=True)
    model, record = check_archive()
    reg = stations(record)
    check_scores(record)
    plan = read(RUN.with_suffix(".inputs") / "manifest.json")
    frames = [predict(model, plan["reserve"][g], g, reg.loc[g]) for g in SITES]
    pd.concat(frames).to_csv(
        DATA / "catchment_maps.csv", index=False, float_format="%.12g"
    )
