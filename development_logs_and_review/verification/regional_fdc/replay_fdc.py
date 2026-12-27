"""Full channel evaluation of the paired small trials. Keep probe scoring separate."""

from concurrent.futures import ProcessPoolExecutor
from time import sleep

import numpy as np
import pandas as pd
import torch
from diagnose import score
from fit_fdc import ARMS, HERE, PASSES, SEEDS, WORK, energy_distance
from hydraulic_score import PLAN_DATA, solve
from independent import predict, restore
from panels import PANELS, panel_case
from replay import log
from serial_channel import kernel

from neuralngen.distributed.diagnostics import validation_rank
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

SOURCE, PROBE = PANELS["pilot"]


def energy(p, y):
    return energy_distance(
        torch.from_numpy(p.copy()), torch.from_numpy(y.copy())
    ).item()


def envelope(local, area, observed, q):
    # All arguments are depths on matching observed hours.
    curves = np.sort(local, axis=1)[:, ::-1]
    low = curves.min(0)
    high = curves.max(0)
    direct = np.sort(area @ local)[::-1]
    measured = np.sort(observed)[::-1]
    routed = np.sort(q)[::-1]
    wcurve = area @ curves
    order = curves.argsort(axis=0)
    cum = area[order].cumsum(0)

    def quantile(p):
        idx = (cum >= p).argmax(0)[None, :]
        return np.take_along_axis(
            curves, np.take_along_axis(order, idx, axis=0), axis=0
        )[0]

    p05, p95 = quantile(0.05), quantile(0.95)
    out = {}
    for tag, x in [("observed", measured), ("direct", direct), ("routed", routed)]:
        gap = np.maximum(0, np.maximum(low - x, x - high))
        out[tag + "_outside_pct"] = 100 * (gap > 1e-10).mean()
        out[tag + "_outside_area90_pct"] = (
            100 * ((x < p05 - 1e-10) | (x > p95 + 1e-10)).mean()
        )
        out[tag + "_gap_mm_h"] = gap.mean()
        out[tag + "_outside5_pct"] = 100 * (gap > np.maximum(1e-10, 0.05 * x)).mean()
        out[tag + "_gap_pct_obs"] = 100 * gap.sum() / measured.sum()
    out["local_width_mm_h"] = np.mean(high - low)
    out["local_spread_mm_h"] = np.mean(p95 - p05)
    out["mean_curve_vs_direct_pct"] = 100 * abs(wcurve - direct).sum() / measured.sum()
    # Keep evenly spaced order statistics plus both ends, never interpolating through zeros.
    ix = np.unique(np.rint(np.linspace(0, len(q) - 1, 201)).astype(int))
    curves_out = pd.DataFrame(
        {
            "rank": ix + 1,
            "exceedance": (ix + 0.5) / len(q),
            **{
                k: v[ix]
                for k, v in {
                    "min": low,
                    "max": high,
                    "p05": p05,
                    "p95": p95,
                    "direct": direct,
                    "routed": routed,
                    "obs": measured,
                    "mean_curve": wcurve,
                }.items()
            },
        }
    )
    return out, curves_out


def metrics(s, q, depth, part, cut):
    y = s.observed[0, cut].numpy()
    row = score(y, q[cut])
    area = np.asarray(s.domain.network.area_km2)
    assert np.isclose(s.gauges[0].area_km2, area.sum())
    mask = np.isfinite(y)
    scale = 3.6 / area.sum()
    sim = q[cut][mask] * scale
    obs = y[mask] * scale
    assert obs.sum() > 0 and np.min(obs) >= 0
    # Express distributional skill in mm/h and relative to observed variation.
    norm = obs.std() + 0.05
    x = np.sort(sim)
    z = np.sort(obs)
    direct = (area / area.sum()) @ depth[:, cut].astype(float)
    row.update(
        {
            "fdc_mm_h": energy(sim, obs),
            "w1_mm_h": abs(x - z).mean(),
            "mean_obs_mm_h": obs.mean(),
            "obs_sd_mm_h": obs.std(),
            "abs_bias_pct": abs(row["bias_pct"]),
            "abs_lag_h": abs(row["lag_h"]),
            "direct_nse": score(y, direct / scale)["nse"],
            "mean_sim_mm_h": sim.mean(),
        }
    )
    row["fdc_std"] = row["fdc_mm_h"] / norm
    row["w1_std"] = row["w1_mm_h"] / norm
    row["w1_pct_obs"] = 100 * row["w1_mm_h"] / obs.mean()
    for label, p in [("low", 0.10), ("median", 0.5), ("high", 0.95), ("peak", 0.99)]:
        idx = round((len(x) - 1) * p)
        row[label + "_obs"] = z[idx]
        row[label + "_sim"] = x[idx]
        row[label + "_err"] = abs(x[idx] - z[idx]) / norm
    if part == "fit":
        return row, None
    out, curves = envelope(
        depth[:, cut][:, mask].astype(float), area / area.sum(), obs, sim
    )
    row.update(out)
    return row, curves


def one(job):
    arm, seed, step, g = job
    known = g in SOURCE
    assert known or g in PROBE
    s, _ = panel_case(PLAN_DATA["train"][g], g, "decade" if known else "short")
    model = restore(WORK / f"{arm}_{seed}/pass{step}.pt")
    uid = model.digest().hex()
    folder = WORK / "flows" / uid
    folder.mkdir(parents=True, exist_ok=True)
    depth = predict(s, model)
    assert depth.shape[1] == (105192 if known else 33600)
    q, stats = solve(s.domain.network, depth, TRAINING_CFL_FACTOR, 0, folder, g)
    record = {
        "arm": arm,
        "seed": seed,
        "step": step,
        "gauge": g,
        "digest": uid,
        "balance_m3": stats["max_balance_m3"],
        "divides": len(depth),
    }
    rows = []
    for part, cut in (
        {"fit": s.train, "future": s.validation} if known else {"probe": s.validation}
    ).items():
        metrics_row, curves = metrics(s, q, depth, part, cut)
        rows.append({**record, "period": part, **metrics_row})
        if curves is not None:
            curves.to_csv(folder / f"{g}_curves.csv", index=False, float_format="%.12g")
    return rows


def collect(records):
    return pd.DataFrame([row for batch in records for row in batch.result()])


def wait_for(path):
    while not path.exists():
        status = (WORK / "fit.status").read_text().strip()
        if status and status != "running" and not path.exists():
            raise RuntimeError(f"Missing {path} after training exited with {status}")
        sleep(2)


def main():
    torch.set_num_threads(1)
    kernel()
    assert set(SOURCE + PROBE) <= set(PLAN_DATA["train"])
    assert set(SOURCE + PROBE).isdisjoint(PLAN_DATA["holdout"])
    with ProcessPoolExecutor(max_workers=10) as pool:
        for seed in SEEDS:
            for arm in ARMS:
                result = HERE / f"replay_{arm}_{seed}.csv"
                if result.is_file():
                    df = pd.read_csv(result, dtype={"gauge": str})
                    for k in PASSES:
                        assert set(df.loc[df.step == k, "digest"]) == {
                            restore(WORK / f"{arm}_{seed}/pass{k}.pt").digest().hex()
                        }
                    continue
                jobs = []
                for step in PASSES:
                    wait_for(WORK / f"{arm}_{seed}/pass{step}.pt")
                    log("submit", arm, seed, step)
                    jobs.extend(pool.submit(one, (arm, seed, step, g)) for g in SOURCE)
                wait_for(WORK / f"{arm}_{seed}/done")
                source = collect(jobs)
                assert len(source) == 48
                val = source[source.period == "future"]
                ranked = []
                for k, group in val.groupby("step", sort=True):
                    rank = validation_rank(
                        {
                            "passed_gauges": group.passed.sum(),
                            "median_nse": group.nse.median(),
                            "median_abs_bias_pct": group.abs_bias_pct.median(),
                        }
                    )
                    ranked.append((rank, k))
                best = min(ranked)[1]
                log("selection", arm, seed, ranked, best)
                other = collect(
                    [
                        pool.submit(one, (arm, seed, k, g))
                        for k in sorted({best, 14})
                        for g in PROBE
                    ]
                )
                full = pd.concat([source, other], ignore_index=True)
                full["selected"] = full.step == best
                assert full.selected.sum() == 20
                full.to_csv(result, index=False, float_format="%.12g")
                log("replay", arm, seed, best, other[other.step == best].passed.sum())


if __name__ == "__main__":
    main()
