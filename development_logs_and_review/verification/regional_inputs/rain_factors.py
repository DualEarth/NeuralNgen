"""Separate precipitation amount, temporal distribution and modest smoothing."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from decompose import REPLAY, measure
from rain_sensitivity import BOUNDARY, END, runoff
from source_data import CLOCK, RUN, TMP, series, table, write
from storm_intervention import advance

from neuralngen.distributed.owp import OWPLSTM


def interventions(v10, nldas, months):
    """Diagnostic hybrids use validation precipitation totals but no flow data."""
    a = v10[1:-1]
    assert len(a) == len(nldas) == len(months)
    ratio = nldas.sum() / a.sum()
    monthly = a.copy()
    possible = True
    for month in np.unique(months):
        keep = months == month
        source = monthly[keep].sum()
        target = nldas[keep].sum()
        if source == 0 and target > 0:
            possible = False
        elif source > 0:
            monthly[keep] *= target / source
    smooth = 0.25 * v10[:-2] + 0.5 * a + 0.25 * v10[2:]
    smooth *= a.sum() / smooth.sum()
    variants = {
        "nldas": nldas,
        "total": a * ratio,
        "pattern": nldas / ratio,
        "smooth": smooth,
    }
    if possible:
        variants["monthly"] = monthly
    for name, p in variants.items():
        assert np.isfinite(p).all() and p.min() >= 0
        target = nldas if name in ("nldas", "total", "monthly") else a
        np.testing.assert_allclose(p.sum(), target.sum(), rtol=1e-10)
    return variants


def score(y, pred, scale, original):
    value = measure(y, pred)
    valid = np.isfinite(y)
    top = valid & (y > np.nanquantile(y, 0.9))
    residual = (pred - y) ** 2
    start = pd.Series((original - y) ** 2).fillna(0).rolling(168).sum().idxmax() - 167
    end = start + 168
    return {
        "nse": value["nse"],
        "nnse": 1 / (2 - value["nse"]),
        "bias_pct": value["bias_pct"],
        "r": value["r"],
        "rmse": value["rmse"],
        "mean_q": value["q_sim_mean"],
        "scale_ratio": value["q_sim_std"] / value["q_std"],
        "bias_term": value["nse_mean_term"],
        "spread_term": value["nse_spread_term"],
        "shape_term": value["nse_correlation_term"],
        "normalized_loss": np.nansum(residual) / (scale**2 * valid.sum()),
        "top10_contribution": residual[top].sum() / (scale**2 * valid.sum()),
        "worst_original_week_contribution": np.nansum(residual[start:end])
        / (scale**2 * valid.sum()),
    }


@torch.no_grad()
def simulate(station, model, digest):
    gauge = station.gauge
    df = series(gauge)
    with np.load(TMP / f"{gauge}_references.npz") as refs:
        nldas = refs["nldas"][BOUNDARY:END]
    if not np.isfinite(nldas).all():
        return []
    key = hashlib.sha256((digest + station.signature).encode())
    key.update(nldas.tobytes())
    for script in (
        "rain_factors.py",
        "storm_intervention.py",
        "rain_sensitivity.py",
        "decompose.py",
    ):
        key.update(Path(__file__).with_name(script).read_bytes())
    result = TMP / f"factors_{gauge}_{key.hexdigest()[:16]}.csv"
    if result.is_file():
        return pd.read_csv(
            result, dtype={"gauge": str}, float_precision="round_trip"
        ).to_dict("records")
    with np.load(REPLAY / f"e3/{gauge}_local.npz") as src:
        assert (
            src["digest"].item() == digest
            and src["signature"].item() == station.signature
        )
        assert src["gauge"].item() == gauge and (CLOCK == src["time"]).all()
        x = torch.from_numpy(src["weather"])
        attrs = torch.from_numpy(src["attributes"])
        w = torch.from_numpy(src["weights"])
        original = src["direct"][BOUNDARY:END] * 3.6 / src["area"].item()
    val = df.iloc[BOUNDARY:END]
    y = val.depth.to_numpy()
    scale = np.nanstd(df.depth.to_numpy()[744:BOUNDARY]) + 0.1
    state = advance(model, x[:BOUNDARY], attrs)
    trial = interventions(
        df.p.to_numpy()[BOUNDARY - 1 : END + 1], nldas, val.index.month
    )
    rows = [
        {
            "gauge": gauge,
            "case": "original",
            "rain_mm": val.p.sum(),
            **score(y, original, scale, original),
        }
    ]
    for name, rain in trial.items():
        weather = x[BOUNDARY:END].clone()
        weather[:, 0] = torch.from_numpy(rain)
        q = runoff(model, weather, attrs, state, w)
        rows.append(
            {
                "gauge": gauge,
                "case": name,
                "rain_mm": rain.sum(),
                **score(y, q, scale, original),
            }
        )
    temp = result.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(result)
    return rows


def factors(data):
    out = []
    for k in ("nse", "nnse", "normalized_loss"):
        x = data.pivot(index="gauge", columns="case", values=k)
        diff = x.nldas - x.original
        total = 0.5 * (x.total - x.original + x.nldas - x.pattern)
        pattern = 0.5 * (x.pattern - x.original + x.nldas - x.total)
        np.testing.assert_allclose(total + pattern, diff, atol=1e-10)
        for g in x.index:
            out.append(
                {
                    "gauge": g,
                    "metric": k,
                    "delta": diff[g],
                    "amount_share": total[g],
                    "pattern_share": pattern[g],
                    "smooth_delta": x.smooth[g] - x.original[g],
                    "monthly_delta": x.monthly[g] - x.original[g],
                }
            )
    return pd.DataFrame(out)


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
        rows.extend(simulate(station, model, digest))
        print(f"{time.monotonic() - start:.1f} s {station.gauge}", flush=True)
    data = pd.DataFrame(rows)
    ref = pd.read_csv(TMP / "rain_progress.csv", dtype={"gauge": str}).query(
        "pass_count==162"
    )
    for tag in ("original", "nldas"):
        a = data[data.case == tag].set_index("gauge")
        b = ref[ref.rain == tag].set_index("gauge").loc[a.index]
        assert len(a) == 37
        np.testing.assert_allclose(a.nse, b.nse, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(a.rain_mm, b.precip_mm)
    shifts = factors(data)
    write(data, "rain_factor_scores.csv")
    write(shifts, "rain_factors.csv")
    print(
        data.groupby("case")[
            ["nse", "nnse", "bias_pct", "r", "scale_ratio", "normalized_loss"]
        ]
        .median()
        .round(5)
    )
    print(
        shifts.groupby("metric")[
            ["delta", "amount_share", "pattern_share", "smooth_delta", "monthly_delta"]
        ]
        .median()
        .round(5)
    )


if __name__ == "__main__":
    main()
