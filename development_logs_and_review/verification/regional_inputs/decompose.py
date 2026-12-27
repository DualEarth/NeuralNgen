"""Attribute paired validation changes in the v10 replay to season and flow."""

import argparse

import numpy as np
import pandas as pd
from check_selection import history
from climate import SEASONS, matched
from source_data import CLOCK, HERE, PERIODS, TMP, TRAIN, VALIDATION, series, table

REPLAY = TMP.parent / "regional_v11"
PASSES = {1: 72, 2: 144, 3: 162}
GROUP = ["pass_count", "mode", "period"]
FLOW = ("zero", "positive_to_p50", "p50_to_p90", "p90_to_p99", "above_p99")


def read(station, epoch, mode):
    df = series(station.gauge)
    path = REPLAY / f"e{epoch}"
    with np.load(path / f"{station.gauge}_local.npz") as src:
        assert src["signature"].item() == station.signature
        assert src["gauge"].item() == station.gauge
        assert (CLOCK == src["time"]).all()
        np.testing.assert_allclose(src["observed"], df.obs, equal_nan=True, atol=1e-11)
        np.testing.assert_allclose(
            src["weather"], df[["p", "t"]].to_numpy(), atol=1e-11
        )
        digest = src["digest"].item()
        sim = src["direct"]
        area = src["area"].item()
        np.testing.assert_allclose(area, station.area_km2)
    if mode == "routed":
        with np.load(path / f"{station.gauge}.npz") as routed:
            assert routed["signature"].item() == station.signature
            assert routed["digest"].item() == digest
            assert routed["gauge"].item() == station.gauge
            sim = routed["q"]
    assert np.isfinite(sim).all() and sim.min() >= 0
    df["pred"] = sim * 3.6 / area
    with np.load(TMP / f"{station.gauge}_references.npz") as other:
        df["other"] = other["other"]
        df["nldas"] = other["nldas"]
    return df


def measure(y, sim):
    """Separate standardized squared bias, spread and decorrelation terms."""
    assert np.isfinite(sim).all()
    mask = np.isfinite(y)
    y, sim = y[mask], sim[mask]
    if not len(y):
        raise ValueError("Whole-period observations are missing")
    sy = np.std(y)
    sq = np.std(sim)
    if sy <= 0:
        raise ValueError("Whole-period observed variance must be positive")
    mu = np.mean(sim - y)
    r = np.mean((y - y.mean()) * (sim - sim.mean())) / (sy * sq) if sq > 0 else np.nan
    nse = 1 - np.mean(np.square(y - sim)) / sy**2
    spread = (1 - sq / sy) ** 2
    bias = (mu / sy) ** 2
    shape = 2 * sq / sy * (1 - r) if sq > 0 else 0.0
    np.testing.assert_allclose(1 - nse, spread + bias + shape, atol=1e-11)
    residual = 1 - nse if nse < 1 else np.nan
    return {
        "valid": len(y),
        "nse": nse,
        "bias_pct": 100 * mu / y.mean(),
        "r": r,
        # Hypothetical optimum if an affine calibration with nonnegative slope
        # could use observations from this same record. Diagnostic only.
        "nse_affine_bound": max(r, 0) ** 2 if sq > 0 else 0.0,
        "q_mean": y.mean(),
        "q_sim_mean": sim.mean(),
        "q_std": sy,
        "q_sim_std": sq,
        "nse_mean_term": bias,
        "nse_spread_term": spread,
        "nse_correlation_term": shape,
        "rmse": np.sqrt(np.mean((sim - y) ** 2)),
        "bias_error_pct": 100 * bias / residual,
        "spread_error_pct": 100 * spread / residual,
        "correlation_error_pct": 100 * shape / residual,
        "simulated_volume_at_observed_zero_pct": 100 * sim[y == 0].sum() / sim.sum()
        if sim.sum() > 0
        else np.nan,
        "observed_mass_at_sim_zero_pct": 100 * y[sim == 0].sum() / y.sum(),
    }


def aggregate(y, sim, hours):
    n = len(y) // hours
    obs = y[: n * hours].reshape(n, hours)
    pred = sim[: n * hours].reshape(n, hours)
    complete = np.isfinite(obs).all(axis=1)
    obs, pred = obs[complete], pred[complete]

    def score(a, b):
        return (
            1 - np.mean((a - b) ** 2) / np.var(a)
            if a.size > 1 and np.var(a) > 0
            else np.nan
        )

    fine = score(obs, pred)
    coarse = score(obs.mean(axis=1), pred.mean(axis=1))
    return {
        f"count_{hours}h": len(obs),
        f"nse_{hours}h": coarse,
        f"hourly_nse_kept_{hours}h": fine,
        f"nse_gain_{hours}h": coarse - fine,
    }


def partitions(obs, months, fit):
    for name, season in SEASONS.items():
        yield "season", name, np.isin(months, season)
    for label, ref in [("flow", obs), ("fit_flow", fit)]:
        # Within-bin ties are kept together. Zero observations form their own stratum.
        q = np.nanquantile(ref, [0.5, 0.9, 0.99])
        b = np.searchsorted(q, obs, side="left") + 1
        b[obs == 0] = 0
        for i, name in enumerate(FLOW):
            yield label, name, b == i


def strata(frame, fit, full):
    valid = frame.depth.notna().to_numpy()
    obs = frame.depth.to_numpy()
    pred = frame.pred.to_numpy()
    residual = pred - obs
    ss_error = np.nansum(residual**2)
    observed = np.nansum(obs)
    metrics = []
    for source, group, subset in partitions(obs, frame.index.month, fit):
        use = subset & valid
        loss = np.sum(residual[use] ** 2)
        metrics.append(
            {
                "axis": source,
                "stratum": group,
                "hours": use.sum(),
                "hours_pct": 100 * use.sum() / valid.sum(),
                "fractional_sse_pct": 100 * loss / ss_error,
                "loss_contribution": full["normalized_loss"] * loss / ss_error,
                "q_volume_pct": 100 * obs[use].sum() / observed,
                "bias_contribution_pt": 100 * residual[use].sum() / observed,
                "rmse": np.sqrt(loss / use.sum()) if use.any() else np.nan,
            }
        )
    return metrics


def dominant_week(frame):
    """Maximum accumulated error in a consecutive 168-hour window."""
    x = frame.reset_index(drop=True)
    err = x.pred - x.depth
    total = np.nansum(err.to_numpy() ** 2)
    window = err.fillna(0).pow(2).rolling(168).sum()
    end = int(window.idxmax())
    start = end - 167
    s = x.loc[start:end]
    index = s.depth.notna()
    b = s[index]
    prefix = x.loc[max(0, start - 168) : end]
    return {
        "start": frame.index[start],
        "stop_exclusive": frame.index[end] + pd.Timedelta(hours=1),
        "valid": len(b),
        "sse_pct": 100 * window.iloc[end] / total,
        "obs_peak_mmh": b.depth.max(),
        "sim_peak_mmh": b.pred.max(),
        "obs_mm": b.depth.sum(),
        "sim_mm": b.pred.sum(),
        "week_precip_mm": s.p.sum(),
        "week_other_aorc_mm": s.other.sum(min_count=168),
        "week_nldas_mm": s.nldas.sum(min_count=168),
        "two_week_precip_mm": prefix.p.sum(min_count=336),
        "two_week_other_aorc_mm": prefix.other.sum(min_count=336),
        "two_week_nldas_mm": prefix.nldas.sum(min_count=336),
    }


def analysis(station, epoch, mode, hist):
    df = read(station, epoch, mode)
    fit = df.depth[(CLOCK >= TRAIN) & (CLOCK < VALIDATION)].to_numpy()
    scale = np.nanstd(fit) + 0.1
    paired = matched(df)
    records = []
    bins = []
    weeks = []
    for p, (name, (start, stop)) in enumerate(PERIODS.items()):
        key = {
            "pass_count": PASSES[epoch],
            "mode": mode,
            "period": name,
            "gauge": station.gauge,
        }
        frame = df.loc[(CLOCK >= start) & (CLOCK < stop)]
        y, sim = frame.depth.to_numpy(), frame.pred.to_numpy()
        stats = measure(y, sim)
        stats["normalized_loss"] = (stats["rmse"] / scale) ** 2
        if mode == "routed":
            ref = hist.loc[name, PASSES[epoch], station.gauge]
            assert stats["valid"] == ref.valid
            np.testing.assert_allclose(
                [stats["nse"], stats["bias_pct"], stats["normalized_loss"]],
                [ref.nse, ref.volume_bias_pct, ref.normalized_mse],
                rtol=1e-9,
                atol=2e-10,
            )
        for hours in [24, 168]:
            stats.update(aggregate(y, sim, hours))
        sample = df.iloc[paired[:2].flatten() if p == 0 else paired[2]]
        m = measure(sample.depth.to_numpy(), sample.pred.to_numpy())
        stats.update(
            {
                f"matched_{field}": m[field]
                for field in ("valid", "nse", "rmse", "bias_pct")
            }
        )
        records.append({**key, **stats})
        weeks.append({**key, **dominant_week(frame)})
        bins.extend({**key, **row} for row in strata(frame, fit, stats))
    return records, bins, weeks


def report(main, bins, weeks, dest):
    m = pd.DataFrame(main)
    b = pd.DataFrame(bins)
    w = pd.DataFrame(weeks)
    joint = GROUP + ["gauge"]
    assert not m.duplicated(joint).any()
    assert (m.groupby(GROUP).size() == 41).all()
    for _, rows in b.groupby("axis"):
        agg = rows.groupby(joint)[
            [
                "hours_pct",
                "fractional_sse_pct",
                "loss_contribution",
                "q_volume_pct",
                "bias_contribution_pt",
            ]
        ].sum()
        np.testing.assert_allclose(
            agg[["hours_pct", "fractional_sse_pct", "q_volume_pct"]], 100
        )
        np.testing.assert_allclose(
            agg.loss_contribution, m.set_index(joint).loc[agg.index, "normalized_loss"]
        )
        np.testing.assert_allclose(
            agg.bias_contribution_pt,
            m.set_index(joint).loc[agg.index, "bias_pct"],
            atol=1e-10,
        )
    agg = (
        b.groupby(GROUP + ["axis", "stratum"])
        .agg(
            with_hours=("hours", lambda x: x.gt(0).sum()),
            hours_pct=("hours_pct", "mean"),
            mean_sse_pct=("fractional_sse_pct", "mean"),
            median_sse_pct=("fractional_sse_pct", "median"),
            mean_loss_contribution=("loss_contribution", "mean"),
            mean_q_volume_pct=("q_volume_pct", "mean"),
            median_bias_contribution_pt=("bias_contribution_pt", "median"),
        )
        .reset_index()
    )
    agg["loss_pct"] = (
        100
        * agg.mean_loss_contribution
        / agg.groupby(GROUP + ["axis"]).mean_loss_contribution.transform("sum")
    )
    out = m.merge(w[joint + ["sse_pct"]], on=joint)
    out["abs_bias"] = out.bias_pct.abs()
    out["passed"] = (out.abs_bias <= 25) & (out.nse >= 0.5)
    summary = (
        out.groupby(GROUP)
        .agg(
            med_nse=("nse", "median"),
            med_abs_bias=("abs_bias", "median"),
            med_bias=("bias_pct", "median"),
            passed=("passed", "sum"),
            mean_normalized_loss=("normalized_loss", "mean"),
            med_affine_bound=("nse_affine_bound", "median"),
            affine_bound_below_target=("nse_affine_bound", lambda x: x.lt(0.5).sum()),
            med_hourly_daily_mask_nse=("hourly_nse_kept_24h", "median"),
            med_hourly_weekly_mask_nse=("hourly_nse_kept_168h", "median"),
            med_weekly_gain=("nse_gain_168h", "median"),
            med_daily_nse=("nse_24h", "median"),
            med_weekly_nse=("nse_168h", "median"),
            med_matched_nse=("matched_nse", "median"),
            mean_bias_error_pct=("bias_error_pct", "mean"),
            mean_spread_error_pct=("spread_error_pct", "mean"),
            mean_correl_error_pct=("correlation_error_pct", "mean"),
            med_week_sse_pct=("sse_pct", "median"),
            majority_week=("sse_pct", lambda x: x.gt(50).sum()),
        )
        .reset_index()
    )
    # Detailed station cells are reproducible from the source-only replay cache.
    b.to_csv(TMP / "strata_by_station.csv", index=False, float_format="%.11g")
    for name, data in [
        ("decomposition", m),
        ("strata", agg),
        ("worst_weeks", w),
        ("replay_summary", summary),
    ]:
        data.to_csv(dest / f"{name}.csv", index=False, float_format="%.11g")
    print(summary.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs", type=int, nargs="+", choices=PASSES, default=sorted(PASSES)
    )
    parser.add_argument("--direct-only", action="store_true")
    parser.add_argument(
        "--available",
        action="store_true",
        help="Summarize all complete replays and save to scratch.",
    )
    args = parser.parse_args()
    modes = ("direct",) if args.direct_only else ("direct", "routed")
    dest = (
        HERE
        if sorted(args.epochs) == sorted(PASSES)
        and not args.direct_only
        and not args.available
        else TMP
    )
    states = table("sources.csv")
    hist = (
        pd.concat([history(period).assign(period=period) for period in PERIODS])
        .set_index(["period", "pass_count", "gauge"])
        .sort_index()
    )
    entries = []
    bins = []
    weeks = []
    for epoch in args.epochs:
        for mode in modes:
            if (
                args.available
                and mode == "routed"
                and not all(
                    (REPLAY / f"e{epoch}/{g}.npz").exists() for g in states.gauge
                )
            ):
                continue
            print("Checking", epoch, mode, flush=True)
            for station in states.itertuples():
                details, cells, week = analysis(station, epoch, mode, hist)
                entries.extend(details)
                bins.extend(cells)
                weeks.extend(week)
    report(entries, bins, weeks, dest)


if __name__ == "__main__":
    main()
