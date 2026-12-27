"""Discharge diagnostics on paired hours, independent of optimizer state."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from neuralngen.utils.performance_measures import nse


def _score(location, obs, pred, times):
    if not np.isfinite(pred).all():
        raise FloatingPointError(f"Nonfinite predictions at {location}")
    valid = np.isfinite(obs)
    score = nse(obs, pred)
    y, p = obs[valid], pred[valid]
    # Near cancellation of signed flows can leave a small positive rounding
    # residue. A percentage bias relative to that residue is undefined.
    net = y.sum()
    roundoff = np.finfo(float).eps * len(y) * np.abs(y).sum()
    peak_lag = np.nan
    if (
        valid.all()
        and len(y) > 1
        and np.count_nonzero(y == y.max()) == 1
        and np.count_nonzero(p == p.max()) == 1
    ):
        dates = pd.DatetimeIndex(times)
        ordered = dates if dates.is_monotonic_increasing else dates.sort_values()
        hour = pd.Timedelta(hours=1)
        if ((ordered[1:] - ordered[:-1]) == hour).all():
            peak_lag = (dates[p.argmax()] - dates[y.argmax()]) / hour
    return {
        "location_id": location,
        "hours": len(obs),
        "valid": int(valid.sum()),
        "nse": score,
        "status": "ok" if np.isfinite(score) else ("constant" if len(y) else "missing"),
        "rmse_m3s": np.sqrt(np.mean((p - y) ** 2)) if len(y) else np.nan,
        "volume_bias_pct": 100 * (p.sum() - net) / net if net > roundoff else np.nan,
        "peak_bias_m3s": p.max() - y.max() if len(y) else np.nan,
        "peak_lag_h": peak_lag,
    }


def correlation_lag(observed, predicted):
    """Best integer lag in hours. Positive means later predicted arrival.

    The same valid observed hours support every shift, even across gaps.
    Require three days of samples and variation in both hydrographs.
    """
    bound = 24
    if len(observed) <= 2 * bound or np.ptp(predicted) == 0:
        return np.nan
    idx = np.flatnonzero(np.isfinite(observed[bound:-bound])) + bound
    if len(idx) < 72:
        return np.nan
    obs = observed[idx]
    if np.ptp(obs) == 0:
        return np.nan
    obs = obs - obs.mean()
    norm = np.sum(obs * obs)
    if not norm:
        return np.nan
    scores = {}
    for shift in range(-bound, bound + 1):
        pred = predicted[idx + shift]
        if np.ptp(pred) == 0:
            continue
        pred = pred - pred.mean()
        scale = np.sqrt(norm * np.sum(pred * pred))
        if scale > 0:
            scores[shift] = np.clip(np.sum(obs * pred) / scale, -1, 1)
    if not scores:
        return np.nan
    # Linear and exponential recessions can have a perfect correlation at
    # many lags. Prefer the shortest shift within numerical precision.
    cutoff = max(scores.values()) - 1e-12
    return min((k for k, score in scores.items() if score >= cutoff), key=abs)


def routing_contrast(study, period, direct_depth, routed):
    """Pair pre-channel volume and routed discharge on the same observed hours."""
    rows = []
    for i, gauge in enumerate(study.gauges):
        y = study.observed[i, period].double().numpy()
        q = direct_depth[i].numpy() * (gauge.area_km2 / 3.6)
        metrics = _score(gauge.location_id, y, q, study.domain.times[period])
        rows.append(
            {
                "location_id": gauge.location_id,
                "direct_nse": metrics["nse"],
                "direct_volume_bias_pct": metrics["volume_bias_pct"],
                "direct_rmse_m3s": metrics["rmse_m3s"],
                "direct_correlation_lag_h": correlation_lag(y, q),
                "routed_correlation_lag_h": correlation_lag(y, routed[i].numpy()),
            }
        )
    return pd.DataFrame(rows)


def gauge_metrics(series):
    """Score each gauge. A positive lag means the simulated maximum came later."""
    return pd.DataFrame(
        _score(
            location,
            group.observed_m3s.to_numpy(dtype=float),
            group.predicted_m3s.to_numpy(dtype=float),
            group.time,
        )
        for location, group in series.groupby("location_id")
    )


class FittingReplay:
    """Keep fitting discharge from the continuous fitting and validation replay.

    The warm-up can end inside a chunk. Never split the forward solve to
    collect metrics, since changing chunk lengths can alter LSTM arithmetic.
    """

    def __init__(self, study, *, projection=None):
        self.study = study
        self.pred = torch.full_like(
            study.observed[:, study.train], torch.nan, dtype=torch.double
        )
        # Timing calibration uses just the upstream mean depth from the same
        # hydraulic replay, on the training slice only.
        self.projection = projection
        self.direct = (
            None if projection is None else torch.full_like(self.pred, torch.nan)
        )
        self.zero_divide_hours = 0
        self.zero_network_hours = 0

    def record(self, chunk, output):
        period = self.study.train
        start = max(chunk.start, period.start)
        stop = min(chunk.stop, period.stop)
        if start >= stop:
            return
        src = slice(start - chunk.start, stop - chunk.start)
        dst = slice(start - period.start, stop - period.start)
        self.pred[:, dst] = self.study.gauge_discharge(output.discharge_m3s[:, src])
        if self.direct is not None:
            self.direct[:, dst] = self.projection @ output.local_mm_h[:, src].double()
        inactive = output.local_mm_h[:, src] == 0
        self.zero_divide_hours += int(inactive.sum())
        self.zero_network_hours += int(inactive.all(dim=0).sum())

    def metrics(self):
        s = self.study
        return pd.DataFrame(
            _score(
                g.location_id,
                s.observed[i, s.train].double().numpy(),
                self.pred[i].numpy(),
                s.domain.times[s.train],
            )
            for i, g in enumerate(s.gauges)
        )


def apply_scales(metrics, gauges, scales):
    """Use a common, training-only denominator for both frozen periods."""
    # Gauge metrics are grouped by name. The network may have a different order.
    by_location = {g.location_id: v for g, v in zip(gauges, scales.tolist())}
    metrics["normalized_mse"] = (
        metrics.rmse_m3s / metrics.location_id.map(by_location)
    ) ** 2
    if not np.isfinite(metrics.loc[metrics.valid > 0, "normalized_mse"]).all():
        raise FloatingPointError("Nonfinite normalized discharge error")


def _bias_summary(metrics):
    """Use separate medians and require both thresholds at the same gauge."""
    bias = metrics.volume_bias_pct.dropna()
    return {
        "median_bias_pct": float(bias.median()) if len(bias) else None,
        "median_abs_bias_pct": float(bias.abs().median()) if len(bias) else None,
        "passed_gauges": int(
            ((metrics.nse >= 0.5) & (metrics.volume_bias_pct.abs() <= 25)).sum()
        ),
    }


# The trained weights are transferred as one complete, frozen regional model.
# All comparisons must use the same sites, hours and hydraulic solver.
SKILL_SELECTION = "joint_pass_count_then_median_nse_then_absolute_bias"


def check_regional_backend(saved, study):
    """Bind the regional fit, optimizer state and replay history to one backend."""
    device = saved.get("device")
    if (
        not device
        or saved.get("cudnn_rnn_precision") != "ieee"
        or study.get("cudnn_rnn_precision") != "ieee"
        or any(
            row.get(key) != device
            for row in (saved, study)
            for key in ("device", "routing_device")
        )
        or any(row.get("routing_device") != device for row in saved["history"])
    ):
        raise ValueError("Regional devices or recurrent precision disagree")
    if saved["passes"]:
        progress = saved.get("progress") or {}
        if any(progress.get(k) != device for k in ("device", "routing_device")):
            raise ValueError("Regional optimizer device disagrees with checkpoint")


def validation_rank(row):
    """Lower ranks win. Equal scores retain the earlier checkpoint."""
    n = row["passed_gauges"]
    score = float(row["median_nse"])
    bias = row["median_abs_bias_pct"]
    if not (np.isfinite(n) and 0 <= n == int(n) and np.isfinite(score)):
        raise ValueError("Invalid validation count or NSE")
    if bias is None:
        # A record without net positive flow has no defined relative bias.
        if n:
            raise ValueError("A passing gauge requires a defined volume bias")
        bias = np.inf
    elif not (np.isfinite(bias) and bias >= 0):
        raise ValueError("Invalid median absolute volume bias")
    return -int(n), -score, float(bias)


def validation_skill(metrics):
    """Reconstruct the three selection statistics from gauge-level records."""
    scores = metrics.loc[metrics.status == "ok", "nse"]
    if scores.empty or not np.isfinite(scores).all():
        raise ValueError("No variable validation observations for model selection")
    return {**_bias_summary(metrics), "median_nse": float(scores.median())}


class EpochEvaluation(NamedTuple):
    metrics: pd.DataFrame
    series: pd.DataFrame
    divides: pd.DataFrame
    fitting: pd.DataFrame
    zero_divide_hours: int
    zero_network_hours: int

    def summary(self, networks):
        """Summarize a frozen-weight replay across the shared hourly clock."""
        val = self.metrics
        fit = self.fitting
        usable = val[val.status == "ok"]
        skill = validation_skill(val)
        # Constant targets have a defined residual even when NSE is undefined.
        loss = float(val.normalized_mse.mean())
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation objective")
        hours = int(fit.hours.iloc[0])
        return {
            **skill,
            **{f"frozen_train_{k}": v for k, v in _bias_summary(fit).items()},
            "frozen_train_loss": float(fit.normalized_mse.mean()),
            "frozen_train_median_nse": float(fit.nse.median()),
            "frozen_train_zero_divide_pct": (
                100.0 * self.zero_divide_hours / (hours * len(self.divides))
            ),
            "frozen_train_zero_network_pct": (
                100.0 * self.zero_network_hours / (hours * networks)
            ),
            "validation_loss": loss,
            "scored_gauges": len(usable),
            "loss_gauges": int(val.normalized_mse.count()),
            "zero_runoff_validation_divides": int(
                (self.divides.local_runoff_mm == 0).sum()
            ),
        }
