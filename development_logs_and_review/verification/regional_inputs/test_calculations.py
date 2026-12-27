"""Synthetic checks on source-only diagnostics independent of the CAMELS files."""

import numpy as np
import pandas as pd
import torch
from blocks import FIT, VAL, by_date, scoring, windows
from check_selection import weighted_median, winners
from check_weather import paired_lags
from climate import matched
from decompose import aggregate, measure, partitions
from historical_records import no_joint_example, trailing
from rain_factors import factors, interventions
from rain_sensitivity import runoff
from regimes import agreement
from source_data import CLOCK
from storm_intervention import advance

from neuralngen.distributed.diagnostics import validation_rank
from neuralngen.distributed.owp import OWPLSTM


def test_synchronized_omissions_match_explicit_masks():
    rng = np.random.default_rng(731)
    x = pd.DataFrame(
        rng.random((len(CLOCK), 2)), columns=["depth", "pred"], index=CLOCK
    )
    x.loc[x.index[::13], "depth"] = np.nan
    folds = windows()
    assert folds.type.value_counts().to_dict() == {
        "week": 360,
        "month": 12,
        "quarter": 4,
        "all": 1,
    }
    stats = scoring(x, folds)
    scale = np.nanstd(x.depth[FIT]) + 0.1
    a = x.loc[VAL].reset_index(drop=True)
    for i in (0, 1, 94, 360, 364, 376):
        test = folds.iloc[i]
        rows = a.loc[(a.index < test.lo) | (a.index >= test.hi)].dropna()
        err = rows.pred - rows.depth
        target = [
            1 - np.mean(err**2) / np.var(rows.depth),
            100 * err.sum() / rows.depth.sum(),
            np.mean(err**2) / scale**2,
        ]
        np.testing.assert_allclose(stats[i], target, atol=1e-11)


def test_time_ranking_with_incomplete_station_record():
    folds = windows().iloc[:2]
    results = np.full((3, 41, len(folds), 3), [0.4, 0.0, 1.0])
    results[0, :, :, 2] = 0.5
    results[1, :, :, 0] = 0.5
    results[2, :, :, 0] = 0.6
    results[2, 0, 0, 1] = 25.0001
    results[:, 0, 1] = np.nan
    joint = by_date(results, folds)
    np.testing.assert_array_equal(joint.gauges, [41, 40])
    np.testing.assert_array_equal(joint.paired_choice, [144, 162])
    np.testing.assert_array_equal(joint.loss_choice, [72, 72])
    np.testing.assert_array_equal(joint.nnse_choice, [162, 162])
    pair = by_date(results[[0, 2]], folds, passes=(72, 162))
    np.testing.assert_array_equal(pair.paired_choice, [162, 162])
    np.testing.assert_allclose(pair.pass_rate_162, [40 / 41, 1])


def test_duplicate_gauges_and_selection_ties():
    values = np.array([2.0, -4.5, 7.2, 0.0, 3.0])
    weights = np.array([[1, 3, 0, 0, 0], [1, 0, 1, 0, 2], [2, 1, 3, 2, 3]])
    np.testing.assert_allclose(
        weighted_median(values, weights),
        [np.median(np.repeat(values, row)) for row in weights],
    )
    rng = np.random.default_rng(952)
    counts = rng.integers(0, 4, size=(100, 3))
    scores = rng.integers(-1, 2, size=(100, 3)) * 0.2
    biases = rng.integers(0, 3, size=(100, 3)) * 15
    preferred = winners(
        {"pass_rate": counts / 41, "median_nse": scores, "median_abs_bias": biases}
    )
    for i, pick in enumerate(preferred):
        ranks = [
            validation_rank(
                {
                    "passed_gauges": counts[i, j],
                    "median_nse": scores[i, j],
                    "median_abs_bias_pct": biases[i, j],
                }
            )
            for j in range(3)
        ]
        assert pick == ranks.index(min(ranks))


def test_weather_support_matches_explicit_dominance():
    rng = np.random.default_rng(1120)
    for scale in (5, 100, 1_000_000):
        a = rng.integers(0, scale, size=(240, 3))
        b = rng.integers(0, scale + 5, size=(140, 3))
        b[:80] = a[:80]
        oracle = ~np.all(a[:, None, :] >= b[None, :, :], axis=-1).any(axis=0)
        np.testing.assert_array_equal(no_joint_example(a, b), oracle)
    mask = np.zeros(380, dtype=bool)
    mask[[0, 350]] = True
    np.testing.assert_array_equal(np.flatnonzero(trailing(mask)), np.r_[0:168, 350:380])


def test_matched_dates_preserve_hour_and_skip_leap_day():
    a = pd.DataFrame({"depth": np.ones(len(CLOCK))}, index=CLOCK)
    a.loc["2011-02-28 05:00", "depth"] = np.nan
    days = matched(a)
    assert days.shape == (3, 8759)
    np.testing.assert_array_equal(
        CLOCK[days[0]].strftime("%m%d%H"), CLOCK[days[2]].strftime("%m%d%H")
    )
    assert "022905" not in CLOCK[days[2]].strftime("%m%d%H")


def test_sign_of_lag_and_no_future_exposure():
    x = pd.Series(np.random.default_rng(315).normal(size=500))
    shifted = x.shift(3, fill_value=0.0)
    assert paired_lags(x, shifted)["lag_h"] == 3
    assert paired_lags(shifted, x)["lag_h"] == -3


def test_flow_groups_and_aggregation():
    y = np.array([0, 0, 0, 0.2, 0.4, 0.6, 0.6, 1, 2, np.nan])
    sim = np.nan_to_num(y) * 0.5
    result = measure(y, sim)
    np.testing.assert_allclose(result["nse_affine_bound"], 1)
    np.testing.assert_allclose(result["nse_correlation_term"], 0, atol=1e-10)
    assert aggregate(y, sim, 2)["count_2h"] == 4
    for target in ("season", "flow", "fit_flow"):
        masks = [
            m
            for label, _, m in partitions(y, pd.Index(np.arange(1, 11)), y[:5])
            if label == target
        ]
        assert np.all(np.sum(masks, axis=0) == 1)


def test_rain_interventions_preserve_assigned_totals():
    a = np.array([7, 2, 6, 0, 0, 3, 0, 1, 8], dtype=float)
    n = np.array([0, 1, 5, 0, 0, 6, 3], dtype=float)
    m = np.array([1, 1, 1, 2, 2, 3, 3])
    variants = interventions(a, n, m)
    for month in np.unique(m):
        use = m == month
        np.testing.assert_allclose(variants["monthly"][use].sum(), n[use].sum())
    np.testing.assert_allclose(variants["total"], n.sum() / a[1:-1].sum() * a[1:-1])
    np.testing.assert_allclose(variants["pattern"], a[1:-1].sum() / n.sum() * n)
    np.testing.assert_allclose(variants["smooth"].sum(), a[1:-1].sum())
    a[5] = 0.0
    n[3] = 1.0
    assert "monthly" not in interventions(a, n, m)


def test_rain_allocation_averages_both_orders():
    f = pd.DataFrame(
        {
            "gauge": "a",
            "case": ["original", "total", "pattern", "nldas", "smooth", "monthly"],
            "nse": [0.2, 0.4, 0.1, 0.7, 0.5, 0.6],
        }
    )
    f["nnse"] = 1 / (2 - f.nse)
    f["normalized_loss"] = 0.09 * (1 - f.nse)
    x = factors(f).set_index("metric")
    np.testing.assert_allclose(x.amount_share + x.pattern_share, x.delta)
    np.testing.assert_allclose(x.loc["nse", "amount_share"], 0.4)
    np.testing.assert_allclose(x.loc["nse", "pattern_share"], 0.1)


@torch.no_grad()
def test_state_branch_preserves_the_unaltered_hourly_sequence():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(271)
        model = OWPLSTM([0.0] * 4, [1.0] * 4, 1.5, 0.5, hidden_size=5)
        model.eval().requires_grad_(False)
        weather = torch.rand(9_632, 2, dtype=torch.float64)
    attributes = torch.tensor([[0, 0.1], [0.6, 0.4], [1, 0.8]], dtype=torch.float64)
    weights = torch.tensor([0.15, 0.25, 0.60], dtype=torch.float64)
    boundary = 9_021
    trajectory, _ = model(weather.expand(len(attributes), -1, -1), attributes)
    expected = weights @ trajectory[:, boundary:].double()
    initial = advance(model, weather[:boundary], attributes)
    cached = tuple(s.clone() for s in initial)
    validation = weather[boundary:]
    changed = validation.clone()
    changed[:, 0] = 0
    altered = runoff(model, changed, attributes, initial, weights)
    restored = runoff(model, validation, attributes, initial, weights)
    reset = runoff(model, validation, attributes, None, weights)
    for start, end in zip(cached, initial, strict=True):
        assert torch.equal(start, end)
    np.testing.assert_allclose(restored, expected.numpy(), rtol=1e-6, atol=1e-7)
    assert not np.allclose(altered, restored)
    assert not np.allclose(reset[:10], restored[:10])


def test_regional_rank_association_centers_each_group():
    x = pd.Series([1, 2, 3, 4, 5, 6])
    y = pd.Series([3, 2, 1, 6, 5, 4])
    huc = pd.Series([1, 1, 1, 7, 7, 7])
    values = agreement(x, y, huc)
    assert values["spearman"] > 0
    for key in ("centered_ranks", "omit_huc2_min", "omit_huc2_max"):
        np.testing.assert_allclose(values[key], -1.0)
