"""Retrospective WY2012 diagnostics for the fixed seed 101 development panels."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parents[1]
ARCHIVE = VERIFY.parents[1] / "runs" / "regional_v11" / "history"
CLOCK = pd.date_range("2000-10-01", "2012-10-01", freq="h", inclusive="left")
START = {"short": "2009-01-01", "decade": "2001-10-01"}
VAL = CLOCK.get_loc(pd.Timestamp("2011-10-01"))
PANEL_SIZE = {"pilot": 8, "confirm": 12}


def read(path):
    return pd.read_csv(path, dtype={"gauge": str})


def records():
    """Check identities before opening a single source time series."""
    areas = read(HERE.parent / "sources.csv").set_index("gauge").area_km2
    assert len(areas) == 41 and areas.index.is_unique and (areas > 0).all()
    endpoints = read(VERIFY / "regional_report" / "endpoints.csv")
    assert len(endpoints) == 33 and endpoints.gauge.is_unique
    assert set(endpoints.gauge) <= set(areas.index)
    assert endpoints.groupby("period").size().to_dict() == {"future": 20, "probe": 13}
    budget = pd.concat(
        read(VERIFY / "regional_trials" / f"budget_{p}_gauges.csv") for p in PANEL_SIZE
    )
    rows = budget.loc[(budget.seed == 101) & (budget["mode"] == "sv")]
    assert rows.continuous_channel.eq(True).all()
    keys = ["panel", "gauge"]
    assert not rows.duplicated(keys + ["period", "clock"]).any()
    assert len(rows) == 106
    for clock, passes in (("short", 51), ("decade", 14)):
        part = rows.loc[rows.clock == clock]
        assert part.pass_count.eq(passes).all()
        expected = endpoints.set_index(keys + ["period"]).sort_index()
        actual = (
            part.loc[part.period != "fit"].set_index(keys + ["period"]).sort_index()
        )
        assert actual.index.equals(expected.index)
        for key in ("nse", "bias_pct", "passed"):
            np.testing.assert_allclose(actual[key], expected[f"{key}_{clock}"])
    return areas, endpoints, rows.set_index(keys + ["period", "clock"])


def station(gauge, areas):
    factor = 3.6 / areas.at[gauge]
    with np.load(ARCHIVE / f"{gauge}.npz", allow_pickle=False) as data:
        assert str(data["gauge"]) == gauge
        np.testing.assert_array_equal(data["time"], CLOCK.to_numpy())
        assert int(data["fit"]) == CLOCK.get_loc(pd.Timestamp(START["decade"]))
        assert int(data["validation"]) == VAL
        p = data["weather"][:, 0]
        q = data["observed"] * factor
    assert p.shape == q.shape == (len(CLOCK),)
    assert np.isfinite(p).all() and (p >= 0).all()
    assert not np.isinf(q).any() and np.nanmin(q) >= 0
    return p, q, factor


def paired(p, q, factor, score):
    """Verify the supplied metric mask using recorded outlet discharge in m³/s."""
    valid = np.isfinite(q)
    y = q[valid]
    assert len(y) == score.valid
    np.testing.assert_allclose(
        [y.mean(), y.max()],
        np.array([score.mean_obs, score.max_obs]) * factor,
        rtol=1e-8,
    )
    return p[valid], y


def training_reference(areas, endpoints, scores):
    """Give each fitted gauge one vote in its panel's historical distribution."""
    records = []
    for r in endpoints.loc[endpoints.period == "future"].itertuples():
        p, q, factor = station(r.gauge, areas)
        for clock, start in START.items():
            fit = slice(CLOCK.get_loc(pd.Timestamp(start)), VAL)
            score = scores.loc[(r.panel, r.gauge, "fit", clock)]
            rain, flow = paired(p[fit], q[fit], factor, score)
            records.append(
                {
                    "panel": r.panel,
                    "clock": clock,
                    "qp": flow.sum() / rain.sum(),
                    "q": flow.mean(),
                }
            )
    ref = (
        pd.DataFrame(records)
        .groupby(["panel", "clock"])
        .agg(
            gauges=("qp", "size"),
            min_qp=("qp", "min"),
            median_qp=("qp", "median"),
            max_qp=("qp", "max"),
            median_q_mm_h=("q", "median"),
        )
    )
    for panel, size in PANEL_SIZE.items():
        assert ref.loc[panel].gauges.eq(size).all()
    return ref


def historical(gauge, p, q):
    """Compare each previous water year with WY2012 on common calendar hours."""
    keep = (CLOCK >= START["decade"]) & ~((CLOCK.month == 2) & (CLOCK.day == 29))
    x, y = (a[keep].reshape(11, 8760) for a in (p, q))
    common = np.isfinite(y[:-1]) & np.isfinite(y[-1])
    annual = pd.DataFrame(
        {
            "gauge": gauge,
            "prior_wy": np.arange(2002, 2012),
            "shared_h": common.sum(1),
            "prior_p_mm": np.where(common, x[:-1], 0).sum(1),
            "wy12_p_mm": np.where(common, x[-1], 0).sum(1),
            "prior_q_mm": np.where(common, y[:-1], 0).sum(1),
            "wy12_q_mm": np.where(common, y[-1], 0).sum(1),
        }
    )
    # Each valid WY2012 hour has weight one. Divide its reference weight
    # equally among earlier years with discharge at that same month, day and hour.
    valid = np.isfinite(y[-1])
    mask = common[:, valid]
    assert mask.any(0).all()
    weights = mask / mask.sum(0)
    prior_q = np.nan_to_num(y[:-1, valid])
    q_sum = (weights * prior_q).sum()
    p_sum = (weights * x[:-1, valid]).sum()
    # Preserve within-hour interannual variation in the historical variance.
    variance = (weights * (prior_q - q_sum / valid.sum()) ** 2).sum() / valid.sum()
    annual["prior_qp"] = annual.prior_q_mm / annual.prior_p_mm
    return annual, {
        "comparison_h": valid.sum(),
        "min_shared_pct": 100 * annual.shared_h.min() / valid.sum(),
        "prior_lower_q_years": (annual.prior_q_mm < annual.wy12_q_mm).sum(),
        "prior_lower_p_years": (annual.prior_p_mm < annual.wy12_p_mm).sum(),
        "q_vs_prior_mean": y[-1, valid].sum() / q_sum,
        "p_vs_prior_mean": x[-1, valid].sum() / p_sum,
        "prior_qp": q_sum / p_sum,
        "prior_sd_mm_h": np.sqrt(variance),
    }


def error_terms(y, predicted_mean, score, prior_sd):
    """Decompose mean squared error into mean, spread and correlation terms."""
    sd = y.std()
    s = score.sd_ratio * sd
    components = np.array(
        [(predicted_mean - y.mean()) ** 2, (s - sd) ** 2, 2 * s * sd * (1 - score.r)]
    )
    mse = (1 - score.nse) * sd**2
    np.testing.assert_allclose(components.sum(), mse, rtol=1e-7)
    bias, spread, correlation = 100 * components / mse
    return {
        "rmse_mm_h": np.sqrt(mse),
        "sd_ratio": score.sd_ratio,
        "mean_error_share_pct": bias,
        "sd_error_share_pct": spread,
        "correlation_share_pct": correlation,
        "mse_over_prior_variance": mse / prior_sd**2,
    }


def summarize(climates, predictions):
    data = predictions.merge(climates, on=["panel", "gauge"], validate="many_to_one")
    for clock, group in data.groupby("clock"):
        low = group.observed_qp < 0.01
        loss = 1 - group.nse
        yield {
            "clock": clock,
            "probes": len(group),
            "q_below_prior_mean": (group.q_vs_prior_mean < 1).sum(),
            "q_below_each_prior_year": (group.prior_lower_q_years == 0).sum(),
            "median_q_vs_prior": group.q_vs_prior_mean.median(),
            "median_p_vs_prior": group.p_vs_prior_mean.median(),
            "closer_to_fitted_qp": group.closer_to_fitted_qp.sum(),
            "closer_to_fitted_rate": group.closer_to_fitted_rate.sum(),
            "median_rmse_mm_h": group.rmse_mm_h.median(),
            "observed_qp_below_1pct": low.sum(),
            "their_share_of_sum_one_minus_nse_pct": 100 * loss[low].sum() / loss.sum(),
        }


def main():
    areas, endpoints, scores = records()
    reference = training_reference(areas, endpoints, scores)
    histories, climates, results = [], [], []
    for r in endpoints.loc[endpoints.period == "probe"].itertuples():
        p, q, factor = station(r.gauge, areas)
        annual, history = historical(r.gauge, p, q)
        histories.append(annual)
        obs = q[VAL:]
        present = np.flatnonzero(np.isfinite(obs))
        rain = p[VAL:][present]
        q_obs = obs[present].sum()
        ratio = q_obs / rain.sum()
        climates.append(
            {
                "panel": r.panel,
                "gauge": r.gauge,
                "valid_h": len(present),
                "max_gap_h": np.diff(np.r_[-1, present, len(obs)]).max() - 1,
                "p_all_mm": p[VAL:].sum(),
                "p_paired_mm": rain.sum(),
                "observed_mm": q_obs,
                "observed_qp": ratio,
                "observed_sd_mm_h": obs[present].std(),
                **history,
            }
        )
        for clock in START:
            baseline = reference.loc[(r.panel, clock)]
            score = scores.loc[(r.panel, r.gauge, "probe", clock)]
            _, y = paired(p[VAL:], obs, factor, score)
            predicted_mean = score.mean_q * factor
            predicted = predicted_mean * len(y)
            np.testing.assert_allclose(
                predicted / q_obs, 1 + score.bias_pct / 100, rtol=1e-8
            )
            qp = predicted / rain.sum()
            results.append(
                {
                    "panel": r.panel,
                    "gauge": r.gauge,
                    "clock": clock,
                    "predicted_mm": predicted,
                    "error_mm": predicted - q_obs,
                    "predicted_qp": qp,
                    "closer_to_fitted_qp": abs(qp - baseline.median_qp)
                    < abs(ratio - baseline.median_qp),
                    "closer_to_fitted_rate": abs(
                        predicted_mean - baseline.median_q_mm_h
                    )
                    < abs(y.mean() - baseline.median_q_mm_h),
                    "nse": score.nse,
                    "bias_pct": score.bias_pct,
                    **error_terms(y, predicted_mean, score, history["prior_sd_mm_h"]),
                }
            )
    conditions = pd.DataFrame(climates)
    predictions = pd.DataFrame(results)
    for name, data in (
        ("training", reference.reset_index()),
        ("conditions", conditions),
        ("paired_years", pd.concat(histories)),
        ("predictions", predictions),
        ("summary", pd.DataFrame(summarize(conditions, predictions))),
    ):
        assert data.notna().all().all()
        data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g")
    print(f"Checked {len(climates)} probes and {len(results)} frozen endpoints.")


if __name__ == "__main__":
    main()
