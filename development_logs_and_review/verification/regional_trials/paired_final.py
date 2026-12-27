"""Compare the operational calibration with both controls on paired WY2012 hours.

No checkpoint selection. Every model is the final update at a fixed budget.
All distributed variants use the full hydraulic channel at deployment.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from controller_seeds import CACHE
from diagnose import score
from independent import restore
from panels import HERE, OUT
from verify_workflow import RUN

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def read(name):
    return pd.read_csv(HERE / f"{name}.csv", dtype={"gauge": str})


def folder(panel, seed):
    if panel == "pilot" and seed == 101:
        model = OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
        return OUT / "workflow_timing/frozen" / model.digest().hex()
    path = Path(f"pass14_{seed}.pt" if panel == "pilot" else "confirm_101.pt")
    return CACHE / restore(CACHE / path).digest().hex()


def records(panel, seed):
    data = read("controller_seeds" if panel == "pilot" else "controller_confirm")
    times = read(f"transport_{panel}_{seed}")
    lumped = read("lumped_pairs")
    idx = ["gauge", "period"]
    data = (
        data[(data.seed == seed) & (data.period != "fit")].set_index(idx).sort_index()
    )
    times = (
        times[(times["mode"] == "sv") & (times.period != "fit")]
        .set_index(idx)
        .sort_index()
    )
    lumped = (
        lumped[
            (lumped.seed == seed)
            & (lumped.panel == panel)
            & (lumped.clock == "decade")
            & (lumped.period != "fit")
        ]
        .set_index(idx)
        .sort_index()
    )
    for check in (lumped, times):
        pd.testing.assert_index_equal(check.index, data.index)
        assert check.updates.eq(7308).all()
    np.testing.assert_allclose(
        times.nse_travel, data.screen_new_nse, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        times.nse_travel, lumped.nse_distributed, rtol=1e-8, atol=1e-8
    )
    assert times.valid_travel.eq(lumped.valid).all()
    path = folder(panel, seed)
    rows = []
    for (gauge, period), pair in data.iterrows():
        orig = times.loc[(gauge, period)]
        base = lumped.loc[(gauge, period)]
        with np.load(OUT.parent / f"history/{gauge}.npz") as f:
            date = pd.DatetimeIndex(f["time"][-8784:])
            assert date.equals(pd.date_range("2011-10-01", periods=8784, freq="h"))
            obs = f["observed"].reshape(-1)[-8784:]
        with np.load(path / f"{gauge}_0.npz") as f:
            assert f["proposal_factor"] == TRAINING_CFL_FACTOR
            assert len(f["q"]) == (105192 if period == "future" else 33600)
            pred = f["q"][-8784:]
        result = score(obs, pred)
        assert result["valid"] == orig.valid_instant == base.valid
        for key in ("nse", "passed", "bias_pct"):
            np.testing.assert_allclose(
                result[key], pair[f"workflow_new_{key}"], rtol=1e-8, atol=1e-8
            )
        rows.append(
            {
                "gauge": gauge,
                "period": period,
                "panel": panel,
                "seed": seed,
                "valid": result["valid"],
                "instant_lag": orig.lag_h_instant,
                "screen_lag": orig.lag_h_travel,
                "regional_lag": result["lag_h"],
                "lumped_nse": base.nse_lumped,
                "instant_nse": orig.nse_instant,
                "screen_nse": orig.nse_travel,
                "regional_nse": result["nse"],
                "lumped_bias": base.bias_lumped,
                "instant_bias": orig.bias_pct_instant,
                "screen_bias": orig.bias_pct_travel,
                "regional_bias": result["bias_pct"],
                "lumped_pass": int(base.passed_lumped),
                "instant_pass": orig.passed_instant,
                "screen_pass": orig.passed_travel,
                "regional_pass": result["passed"],
            }
        )
    return pd.DataFrame(rows)


def describe(all_pairs):
    rows = []
    for scope, d in all_pairs:
        for period, part in d.groupby("period"):
            for arm in ["lumped", "instant", "screen", "regional"]:
                n = part[f"{arm}_nse"]
                b = part[f"{arm}_bias"]
                passed = part[f"{arm}_pass"]
                assert passed.eq((n >= 0.5) & (b.abs() <= 25)).all()
                lag = part.get(f"{arm}_lag", pd.Series(dtype=float))
                rows.append(
                    {
                        "scope": scope,
                        "period": period,
                        "arm": arm,
                        "pairs": len(part),
                        "gauges": part.gauge.nunique(),
                        "nse": n.median(),
                        "abs_bias": b.abs().median(),
                        "passed": int(passed.sum()),
                        "lag": lag.median(),
                        "regional_nse_gain": (part.regional_nse - n).median(),
                        "regional_nse_better": int((part.regional_nse > n).sum()),
                        "regional_bias_better": int(
                            (part.regional_bias.abs() < b.abs()).sum()
                        ),
                        "regional_timing_better": (
                            part.regional_lag.abs() < lag.abs()
                        ).sum()
                        if len(lag)
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pairs = pd.concat(
        [records("pilot", k) for k in [101, 211, 353]] + [records("confirm", 101)],
        ignore_index=True,
    )
    assert len(pairs) == 57 and pairs.gauge.nunique() == 33
    stats = describe(
        [
            ("common", pairs[pairs.seed == 101]),
            ("pilot", pairs[pairs.panel == "pilot"]),
            ("confirm", pairs[pairs.panel == "confirm"]),
        ]
    )
    pairs.to_csv(HERE / "paired_final.csv", index=False, float_format="%.11g")
    stats.to_csv(HERE / "paired_summary.csv", index=False, float_format="%.10g")
    print(stats.round(4).to_string(index=False))
