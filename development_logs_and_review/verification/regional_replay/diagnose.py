"""Paired hourly skill, lag, storm and local runoff diagnostics from source replays."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[2] / "runs/regional_v11"
VERSION = HERE.parents[2] / "runs/owp_snow_distributed_v10"
PERIODS = {"fit": slice(744, 24816), "validation": slice(24816, 33600)}
CHECKS = {1: 72, 2: 144, 3: 162}


def correlation(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / denom) if denom > 0 else np.nan


def lag(y, q, bound=24):
    # Compare identical observed hours over candidate shifts. A positive
    # offset means simulated flow arrives later than the reference.
    i = np.flatnonzero(np.isfinite(y[bound:-bound])) + bound
    if len(i) < 72 or y[i].std() == 0:
        return np.nan, np.nan
    ref = y[i]
    scores = np.array([correlation(ref, q[i + k]) for k in range(-bound, bound + 1)])
    if not np.isfinite(scores).any():
        return np.nan, np.nan
    peak = np.nanmax(scores)
    ties = np.flatnonzero(scores == peak) - bound
    return int(ties[np.argmin(np.abs(ties))]), float(peak)


def peaks(y, count=5, bound=36):
    """Highest positive observed maxima with a complete 73 h neighbourhood."""
    finite = np.isfinite(y)
    complete = (
        np.convolve(finite.astype(int), np.ones(2 * bound + 1, dtype=int), mode="same")
        == 2 * bound + 1
    )
    eligible = np.flatnonzero(complete & (y > 0))
    choices = []
    for k in eligible[np.argsort(-y[eligible], kind="stable")]:
        if all(abs(p - k) > 2 * bound for p in choices) and y[k] == np.max(
            y[k - bound : k + bound + 1]
        ):
            choices.append(k)
            if len(choices) == count:
                break
    return choices


def score(y, q):
    if not np.isfinite(q).all():
        raise FloatingPointError("Non-finite prediction")
    mask = np.isfinite(y)
    obs, sim = y[mask], q[mask]
    nse = 1 - np.mean((obs - sim) ** 2) / obs.var() if obs.var() > 0 else np.nan
    bias = 100 * (sim.sum() / obs.sum() - 1) if obs.sum() > 0 else np.nan
    r = correlation(obs, sim)
    k, r_best = lag(y, q)
    return {
        "valid": mask.sum(),
        "nse": nse,
        "bias_pct": bias,
        "passed": int(nse >= 0.5 and abs(bias) <= 25),
        "r": r,
        "sd_ratio": sim.std() / obs.std(),
        "lag_h": k,
        "r_shifted": r_best,
        "zero_pct": 100 * (sim == 0).mean(),
        "mean_q": sim.mean(),
        "mean_obs": obs.mean(),
        "max_q": sim.max(),
        "max_obs": obs.max(),
    }


def summarize(frame, keys):
    return (
        frame.groupby(keys)
        .agg(
            gauges=("gauge", "size"),
            passed=("passed", "sum"),
            median_nse=("nse", "median"),
            positive=("nse", lambda x: (x > 0).sum()),
            med_abs_bias_pct=("bias_pct", lambda x: x.abs().median()),
            med_bias_pct=("bias_pct", "median"),
            med_r=("r", "median"),
            med_sd_ratio=("sd_ratio", "median"),
            med_lag_h=("lag_h", "median"),
            lag_defined=("lag_h", "count"),
            positive_lag=("lag_h", lambda x: (x > 0).sum()),
            negative_lag=("lag_h", lambda x: (x < 0).sum()),
            clipped_lag=("lag_h", lambda x: (x.abs() == 24).sum()),
        )
        .reset_index()
    )


def compare(gauge, stage, period, y, direct, routed, time):
    key = {"gauge": gauge, "pass_count": stage, "period": period}
    stats = [
        {**key, "mode": mode, **score(y, q)}
        for mode, q in (("direct", direct), ("routed", routed))
    ]
    delay, r = lag(direct, routed)
    delta = {
        "hydraulic_lag_h": delay,
        "hydraulic_r_at_lag": r,
        "nse_change": stats[1]["nse"] - stats[0]["nse"],
        "abs_bias_change_pct": abs(stats[1]["bias_pct"]) - abs(stats[0]["bias_pct"]),
    }
    events = []
    for i in peaks(y):
        event = {"utc": str(time[i]), "observed": y[i]}
        for label, q in (("direct", direct), ("routed", routed)):
            local = q[i - 36 : i + 37]
            peak = int(np.argmax(local))
            event[label + "_peak"] = local[peak]
            event[label + "_lag_h"] = peak - 36 if local.max() > local.min() else np.nan
            event[label + "_peak_ratio"] = local[peak] / y[i]
        events.append({**key, **event})
    return stats, {**key, **delta}, events


def analyze(epoch, local_only=False):
    folder = SCRATCH / f"e{epoch}"
    rows, changes, events, locations = [], [], [], []
    source = "*_local.npz" if local_only else "*_reference.npz"
    for f in sorted(folder.glob(source)):
        with np.load(f) as data:
            g = data["gauge"].item()
            routed = folder / f"{g}.npz"
            if not local_only and not routed.exists():
                continue
            if not local_only:
                with np.load(routed) as sim:
                    assert (
                        data["signature"] == sim["signature"]
                        and data["digest"] == sim["digest"]
                    )
                    q = sim["q"]
                    locations.append(
                        {
                            "gauge": g,
                            "pass_count": CHECKS[epoch],
                            "cells": sim["cells"].item(),
                            "steps": sim["steps"].sum(),
                            "mean_step_s": 3600 * len(q) / sim["steps"].sum(),
                            "max_balance_m3": abs(sim["residual"]).max(),
                        }
                    )
            obs, direct, time = data["observed"], data["direct"], data["time"]
            for period, sl in PERIODS.items():
                if local_only:
                    rows.append(
                        {
                            "gauge": g,
                            "pass_count": CHECKS[epoch],
                            "period": period,
                            "mode": "direct",
                            **score(obs[sl], direct[sl]),
                        }
                    )
                    continue
                stats, shift, storms = compare(
                    g, CHECKS[epoch], period, obs[sl], direct[sl], q[sl], time[sl]
                )
                rows.extend(stats)
                changes.append(shift)
                events.extend(storms)
    return rows, changes, events, locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    all_results = [analyze(e, args.local) for e in CHECKS]
    tables = {
        k: pd.DataFrame([row for rows in items for row in rows])
        for k, items in zip(
            ["scores", "changes", "storms", "hydraulics"], zip(*all_results)
        )
    }
    df = tables["scores"]
    if df.empty:
        return
    summary = summarize(df, ["period", "pass_count", "mode"])
    tables["summary"] = summary
    if not args.partial and not args.local:
        assert (
            len(df) == 492
            and df.groupby(["pass_count", "mode", "period"])
            .gauge.nunique()
            .eq(41)
            .all()
        )
        assert not df.duplicated(["gauge", "pass_count", "mode", "period"]).any()
        for tag, frame in tables.items():
            frame.to_csv(HERE / f"{tag}.csv", index=False, float_format="%.10g")
    else:
        for tag, frame in tables.items():
            frame.to_csv(
                SCRATCH / f"{'local' if args.local else 'partial'}_{tag}.csv",
                index=False,
            )
    print(summary.round(3).to_string(index=False))
    if not tables["changes"].empty:
        print(
            tables["changes"]
            .groupby(["period", "pass_count"])
            .median(numeric_only=True)
            .round(3)
        )


if __name__ == "__main__":
    main()
