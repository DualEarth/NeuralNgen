"""Sensitivity of measured timing to water year and the largest annual peaks."""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from measure import real_paths
from serial_channel import route
from signals import lag
from timing_data import HERE, REAL_CUT, checksum, infer, load_weights, read


def response(y, q):
    k, h, r = lag(y, q)
    if not np.isfinite(k):
        return {}
    radius = 48
    ref = y[radius:-radius]
    pred = q[radius:-radius]
    valid = np.isfinite(ref)
    if np.sum(valid) < 1000:
        return {}
    y0 = ref[valid]
    shifted = q[radius + k : len(q) - radius + k][valid]
    r0 = np.corrcoef(y0, pred[valid])[0, 1]
    check = np.corrcoef(y0, shifted)[0, 1]
    np.testing.assert_allclose(r, check, rtol=1e-9, atol=1e-9)
    return {
        "interior_hours": valid.sum(),
        "whole_h": k,
        "lag_h": h,
        "r_zero": r0,
        "r_opt": r,
        "gain_r": r - r0,
        "nse_zero": 1 - np.mean((y0 - pred[valid]) ** 2) / np.var(y0),
        "nse_shifted": 1 - np.mean((y0 - shifted) ** 2) / np.var(y0),
    }


def yearly(c, method, channel, q):
    base = {"gauge": c.gauge, "student": method, "channel": channel}
    times = pd.DatetimeIndex(c.utc[REAL_CUT])
    year = times.year + (times.month >= 10)
    assert set(year) == set(range(2002, 2012))
    obs = c.outlet[REAL_CUT]
    without = obs.copy()
    for wy in range(2002, 2012):
        window = np.flatnonzero(year == wy)
        valid = window[np.isfinite(obs[window])]
        if len(valid):
            peak = valid[np.argmax(obs[valid])]
            without[max(0, peak - 48) : peak + 49] = np.nan
        score = response(obs[window], q[window])
        yield {**base, "period": str(wy), "valid_hours": len(valid), **score}
    for name, y in (("all", obs), ("without_annual_peak", without)):
        yield {
            **base,
            "period": name,
            "valid_hours": np.isfinite(y).sum(),
            **response(y, q),
        }


def main():
    torch.set_num_threads(1)
    start = monotonic()
    cases = read("real")
    paths, seed = real_paths(
        ["pilot_decade_identity_101_14", "pilot_decade_carried_101_14"], 14
    )
    assert seed == 101
    audit = pd.read_csv(
        HERE / "real_101_14_hydraulics.csv", dtype={"gauge": str}
    ).set_index(["gauge", "input"])
    scores = pd.read_csv(HERE / "real_101_14_timing.csv", dtype={"gauge": str})
    scores = scores[scores.level.eq("outlet")].set_index(["gauge", "method"])
    table = []
    for method, path in zip(("identity", "layers"), paths):
        baseline = infer(cases, load_weights(path), REAL_CUT.stop)
        for c, local in zip(cases, baseline):
            checks = audit.loc[(c.gauge, method)]
            assert checks.local_sha256 == checksum(local)
            routed, _ = route(c.network, local)
            assert checks.routed_sha256 == checksum(routed)
            for channel, q in (("direct", c.direct(local)), ("nonlinear", routed)):
                rows = list(yearly(c, method, channel, q[REAL_CUT]))
                overall = scores.loc[(c.gauge, f"{method}_{channel}")]
                assert abs(rows[-2]["lag_h"] - overall.flow_lag_h) < 1e-7
                table.extend(rows)
            print(method, c.gauge, round(monotonic() - start, 1), flush=True)
    out = pd.DataFrame(table)
    out.to_csv(HERE / "real_fit_years.csv", index=False, float_format="%.10g")
    p = out.query("channel=='nonlinear'").pivot(
        index=["gauge", "period"], columns="student", values="lag_h"
    )
    p["difference"] = p.identity - p.layers
    annual = p[~p.index.get_level_values(1).isin(["all", "without_annual_peak"])]
    print(annual.groupby(level=0).median().round(3).to_string())
    print(
        "defined",
        annual.difference.count(),
        "of",
        len(annual),
        "later",
        (annual.difference > 0).sum(),
    )
    print(
        p.loc[(slice(None), ["all", "without_annual_peak"]), :]
        .groupby(level=1)
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
