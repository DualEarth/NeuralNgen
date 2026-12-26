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
    """Collect only gauge discharge while validation initializes its states.

    The warm-up can end inside a chunk. Never split the forward solve to
    collect metrics, since changing chunk lengths can alter LSTM arithmetic.
    """

    def __init__(self, study):
        self.study = study
        self.pred = torch.full_like(
            study.observed[:, study.train], torch.nan, dtype=torch.double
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
        if usable.empty:
            raise ValueError("No variable validation observations for model selection")
        # Constant targets have a defined residual even when NSE is undefined.
        loss = float(val.normalized_mse.mean())
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation objective")
        hours = int(fit.hours.iloc[0])
        return {
            **_bias_summary(val),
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
            "median_nse": float(usable.nse.median()),
            "scored_gauges": len(usable),
            "loss_gauges": int(val.normalized_mse.count()),
            "zero_runoff_validation_divides": int(
                (self.divides.local_runoff_mm == 0).sum()
            ),
        }
