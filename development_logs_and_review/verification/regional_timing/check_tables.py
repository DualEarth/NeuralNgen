"""Audit the recorded timing tables without any network files or model weights."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SITES = {
    "03455500",
    "02465493",
    "08050800",
    "02395120",
    "09508300",
    "01170100",
    "11451100",
    "08082700",
}


def read(file):
    table = pd.read_csv(HERE / (file + ".csv"), dtype={"gauge": str})
    if "gauge" in table:
        assert set(table.gauge) == SITES
    return table


def check_timing(tag, sites):
    d = read(tag + "_timing")
    real = tag.startswith("real")
    n_periods = 1 if real else 2
    assert d.level.isin(["divide", "pooled", "outlet"]).all()
    assert not d.duplicated(["level", "method", "gauge", "divide", "period"]).any()
    assert not d.query("level=='outlet'").flow_lag_h.isna().any()
    assert (
        d.groupby(["period", "level", "method"], observed=True)
        .gauge.nunique()
        .eq(8)
        .all()
    )
    assert (d.edge_events <= d.timed).all() and (d.timed <= d.events).all()
    local = d[d.level.eq("divide")]
    assert len(local) == 116 * n_periods * (2 if real else 3)
    assert abs(local[local.method.eq("path")].shape_fraction - 1).max() < 1e-7
    matches = (
        local[["gauge", "divide"]]
        .drop_duplicates()
        .merge(sites, on=["gauge", "divide"], validate="1:1")
    )
    assert len(matches) == 116
    hydro = read(tag + "_hydraulics")
    assert len(hydro) == 8 * (2 if real else 3)
    assert hydro.max_balance_m3.max() < 1.0e-5
    pulses = read(tag + "_pulses")
    assert len(pulses) == (2 * 8 * 80 if real else 2 * 3 * 8 * 12)
    assert (
        pulses.groupby(["method", "level", "gauge"]).size().eq(80 if real else 12).all()
    )
    assert (pulses.temp_k >= 276.15).all() and (pulses.rain_mm > 0.0).all()
    assert pulses.negative_mm.min() >= -1.0e-8
    audit = read(tag + "_pulse_audit")
    checks = hydro.assign(method=hydro.input.replace({"twice": "truth"})).merge(
        audit, on=["gauge", "method"], validate="1:1"
    )
    assert len(checks) == len(hydro)
    assert checks.local_sha256.eq(checks.local_hash).all()
    if not real:
        assert checks.query("method!='truth'").eval("channel_hash==routed_sha256").all()
    assert audit.max_branch_diff_mm_h.max() < 1e-5
    return pulses


def check_teacher(name, sites):
    data = read(name + "_reference")
    assert data.divides.sum() == 116 and data.hours.eq(13848).all()
    assert data.max_abs_m3_s.max() < 1e-7
    for k in (1, 25, 50, 100):
        audit = read(f"{name}_audit_101_{k}")
        assert len(audit) == 32 and audit.divides.sum() == 116 * 4
        assert (
            audit.local_max_nse_diff.max() < 1e-3
            and audit.local_max_bias_pp.max() < 0.05
        )
    assert audit.outlet_nse_diff.max() < 1e-3
    return check_timing(name + "_101_100", sites)


def main(spatial):
    sites = read("paths")
    assert len(sites) == 116
    np.testing.assert_allclose(sites.groupby("gauge").weight.sum(), 1, atol=1.0e-9)
    real = check_timing("real_101_14", sites)
    assert real.hour.max() < 96408
    for key in ("real_101_14_checks", "real_seed_211_checks", "real_seed_353_checks"):
        z = read(key)
        assert (
            z.fit_nse_diff.abs().max() < 1e-4 and z.fit_bias_diff_pp.abs().max() < 0.05
        )
        assert z.local_max_abs_mm_h.notna().all() and z.local_max_abs_mm_h.max() < 1e-5
    precision = pd.concat([read("real_precision_" + g) for g in ("matched", "seeds")])
    assert len(precision.query("solver=='mc5'")) == 32
    assert (
        precision.abs_nse_diff.max() < 1.0e-4
        and precision.abs_flow_lag_h_diff.max() < 1.0e-3
    )
    base = read("conservative_paired")
    assert len(base) == 32
    assert base.min_depth_mm_h.min() >= 0
    assert base.max_area_sum_error_mm_h.max() < 1.0e-12
    assert base.max_divide_total_error_mm.max() < 1.0e-12
    assert base[base.experiment.eq("cancelled")].projection_peak_mm_h.max() < 1.0e-12
    assert base[base.experiment.eq("permutation")].projection_peak_mm_h.min() > 1.0e-5
    assert read("conservative_steady").shape[0] == 96
    replicated = check_teacher("replicated", sites)
    if spatial:
        other = check_teacher("spatial", sites)
        fields = ["gauge", "period", "method", "level", "hour", "utc", "rain_mm"]
        pd.testing.assert_frame_equal(replicated[fields], other[fields])
        crossed = read("crossed_basins")
        assert len(crossed) == 512
        control = HERE.parent / "regional_trials/spatial_contrast.csv"
        if control.exists():
            checks = (
                pd.read_csv(control, dtype={"gauge": str})
                .rename(columns={"trained": "train"})
                .replace({"shared": "replicated"})
            )
            paired = crossed[crossed.level.eq("pooled")].merge(
                checks,
                on=["gauge", "period", "method", "train", "weather"],
                validate="one_to_one",
            )
            assert len(paired) == 128
            difference = np.max(abs(paired.nse - paired.mean_depth_nse))
            assert difference < 1.0e-5
            print(
                f"Paired weather score check across 128 records. Maximum NSE difference {difference:.3g}"
            )
        assert len(read("crossed_checks")) == 32
        assert not read("weather_difference").empty
    print("All recorded timing checks passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before-spatial", action="store_true")
    main(not cli.parse_args().before_spatial)
