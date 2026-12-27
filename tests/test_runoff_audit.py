"""A dry counterfactual never modifies the observed-weather forecast."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import Domain, Study, _gauges
from neuralngen.distributed.diagnostics import correlation_lag
from neuralngen.distributed.fabric import load_network, write_example_gpkg
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import owp_diagnostics

    return owp_diagnostics


def test_both_recessions_use_the_same_real_boundary_and_all_2184_hours(audit):
    class Recorder:
        training = False
        network = torch.nn.Module()
        network.dropout = torch.nn.Dropout(0.1).eval()

        def __call__(self, weather, attrs, state):
            assert not torch.is_grad_enabled()
            assert (weather[:, :, 0] == 0.0).all()
            kelvin = float(weather[0, 0, 1])
            assert kelvin in (278.0, 288.0)
            assert (weather[:, :, 1] == kelvin).all()
            t = torch.arange(1, weather.shape[1] + 1)
            q = state[:, None] + t + kelvin
            return q, state + len(t)

    h = torch.tensor([12.0, 100.0])
    result = audit.dry_recession(Recorder(), torch.zeros(2, 2), h)
    for temp in (278, 288):
        for week in (4, 13):
            np.testing.assert_array_equal(
                result[f"dry_{temp}K_week{week}_mm_h"],
                h.numpy() + temp + 168 * week - 83.5,
            )
    np.testing.assert_array_equal(
        result["dry_week13_max_mm_h"], result["dry_288K_week13_mm_h"]
    )
    assert h.tolist() == [12.0, 100.0]


def test_realistic_diagnostics_keep_spatial_rows_and_clock(
    tmp_path, monkeypatch, audit
):
    monkeypatch.setattr(tr, "CHUNK_HOURS", 9)
    net = load_network(write_example_gpkg(tmp_path / "fixture.gpkg"))
    times = pd.date_range("2009-01-01", periods=34, freq="h")
    t = torch.arange(len(times), dtype=torch.double)
    weather = torch.stack((t % 3, 270 + t % 10), dim=1)
    attrs = torch.tensor([[200, 4], [300, 6], [400, 7]], dtype=torch.double)
    domain = Domain(net, times, weather.expand(3, -1, -1), attrs)
    gauges = _gauges(net, {"wb-3"}, None)
    obs = (t % 8)[None]
    obs[:, 10:19] = torch.nan
    study = Study(domain, gauges, obs, slice(5, 24), slice(24, 32), slice(32, 34))
    region = audit.RegionalStudy(
        [study], response_recipe={"proposal_factor": TRAINING_CFL_FACTOR}
    )
    system = region.systems[0]
    assert system.channel.proposal_factor == TRAINING_CFL_FACTOR
    reference = tr.evaluate(system, study)
    result = region.validation()
    assert all(p.requires_grad for p in region.local.parameters())
    assert result.divides.divide_id.tolist() == list(net.divide_ids)
    assert (
        result.divides.train_precipitation_mm == weather[5:24, 0].sum().item()
    ).all()
    assert result.divides.train_active_fraction.between(0, 1).all()
    np.testing.assert_allclose(
        result.series.predicted_m3s,
        reference.series.predicted_m3s,
        rtol=1e-5,
        atol=1e-8,
    )
    # Compute a second reference with the original chronological time steps.
    # Integrate generated volume over unequal divide areas without routing.
    state = None
    depth = []
    with torch.no_grad():
        for start, stop in ((0, 24), (24, 32)):
            for span in tr._chunks(start, stop):
                local, state = region.local(domain.forcing[:, span], attrs, state)
                depth.append(local.double().numpy())
    instantaneous = np.asarray(net.area_km2) @ np.concatenate(depth, axis=1) / 3.6
    for cut, metrics in (
        (study.train, result.fitting),
        (study.validation, result.metrics),
    ):
        y = obs[0, cut].numpy()
        use = np.isfinite(y)
        pred = instantaneous[cut][use]
        difference = pred - y[use]
        row = metrics.iloc[0]
        assert row.direct_rmse_m3s == pytest.approx(np.sqrt((difference**2).mean()))
        assert row.direct_nse == pytest.approx(
            1 - (difference**2).mean() / y[use].var()
        )
        assert row.direct_volume_bias_pct == pytest.approx(
            100 * difference.sum() / y[use].sum()
        )
        assert np.isnan(row.direct_correlation_lag_h)
        assert np.isnan(row.routed_correlation_lag_h)
    assert result.fitting.valid.iloc[0] == 10
    assert audit.audit_summary(result.divides)["dry_flag_divides"] == sum(
        result.divides.dry_flag
    )
    assert np.isfinite(result.divides.dry_week13_max_mm_h).all()


def test_transfer_examples_match_hourly_inference_across_storm(audit):
    from neuralngen.distributed.owp import OWPLSTM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(108)
        model = OWPLSTM(
            [0.12, 281.0, 760.0, 32.0], [0.8, 8.0, 500.0, 28.0], 0.3, 0.2
        ).eval()
    with pytest.raises(ValueError, match="frozen"):
        audit.transfer_check(model.train())
    model.eval()
    with torch.no_grad():
        records = audit.transfer_check(model)
        assert records.site.unique().tolist() == ["low", "high"]
        for _, d in records.groupby("site"):
            assert d.hour.tolist() == list(range(336))
            assert d.loc[d.hour.between(167, 168), "APCP_surface"].tolist() == [
                3.0,
                3.0,
            ]
            a = torch.from_numpy(d[["elev_mean", "slope_mean"]].to_numpy()[:1])
            x = torch.from_numpy(d[["APCP_surface", "TMP_2maboveground"]].to_numpy())
            h, rate = None, []
            for t in x:
                q, h = model(t.view(1, 1, 2), a, h)
                rate.append(q.item())
            np.testing.assert_allclose(d.local_runoff_mm_h, rate, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(
                d.lateral_m3_s, d.local_runoff_mm_h * d.area_km2 / 3.6
            )


@pytest.mark.parametrize("shift", [-24, -9, 0, 6, 24])
def test_correlation_lag_pairs_common_observations(shift):
    y = np.random.default_rng(614).normal(size=480)
    q = np.roll(y, shift)
    y[120:290] = np.nan
    assert correlation_lag(y, q) == shift


def test_lag_requires_variation_and_three_days_of_common_support():
    y = np.random.default_rng(887).normal(size=120)
    assert correlation_lag(y, y) == 0
    assert np.isnan(correlation_lag(y[:-1], y[:-1]))
    assert np.isnan(correlation_lag(np.full_like(y, 0.1), y))
    assert np.isnan(correlation_lag(y, np.full_like(y, 0.1)))
    assert np.isnan(correlation_lag(y * np.nan, y))
    pattern = np.tile([0.0, 1.0], 60)
    assert correlation_lag(pattern, pattern) == 0


def test_identical_ramps_and_recessions_do_not_imply_travel():
    for y in (
        np.linspace(1, 2, 8760),
        np.exp(-np.arange(8760) / 48),
        np.exp(-np.arange(87648) / 48),
    ):
        assert correlation_lag(y, y) == 0
