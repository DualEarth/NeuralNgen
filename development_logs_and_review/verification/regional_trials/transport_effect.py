"""Isolate the effect of learning against travel at a fixed 7,308 updates.

Each pair uses the same source arrays, seed and optimizer. Only the runoff
to gauge transformation in the loss differs. Repeat each evaluation with
both channel solvers. Check all common observation statistics by gauge.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from budget import check
from panels import HERE, OUT, PANELS
from replay import log

EXPERIMENTS = [("pilot", s) for s in (101, 211, 353)] + [("confirm", 101)]


def schedule(panel, seed, trial_id="identity"):
    a = f"{panel}_decade_{trial_id}_{seed}_14"
    b = f"{panel}_decade_carried_{seed}_14"
    configs = []
    for key in (a, b):
        trial = OUT / key
        assert (trial / "done").exists()
        cfg = json.loads((trial / "config.json").read_text())
        steps = pd.read_csv(trial / "passes.csv")
        assert steps.pass_count.tolist() == list(range(1, 15))
        assert steps.updates.tolist() == [522] * 14
        assert cfg["seed"] == seed
        configs.append(cfg)
    if trial_id == "identity":
        assert configs[0]["recipe"].pop("timing") == "identity"
        assert configs[1]["recipe"].pop("timing") == "layers"
    else:
        assert trial_id == "slow"
        assert configs[0]["recipe"].pop("chrono") is True
        assert configs[1]["recipe"].pop("chrono") is False
    assert configs[0] == configs[1]
    return a, b


def compare(panel, seed, workers, trial, suffixes):
    a, b = schedule(panel, seed, trial)
    gauges, probes = PANELS[panel]
    log("matched comparison", a)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = pool.map(check, [(a, 14, g) for g in gauges + probes])
        experiment = pd.DataFrame(chain.from_iterable(entries))
    experiment = experiment.assign(updates=7308)
    reference = pd.read_csv(HERE / f"budget_{panel}_gauges.csv", dtype={"gauge": str})
    reference = reference[reference.name == b]
    keys = ["panel", "seed", "gauge", "period", "mode", "updates"]
    cols = ["lag_h", "passed", "nse", "bias_pct", "valid", "mean_obs", "max_obs", "r"]
    for frame in [experiment, reference]:
        assert len(frame) == 3 * (2 * len(gauges) + len(probes))
        assert set(frame.gauge) == set(gauges) | set(probes)
        assert frame.loc[frame["mode"] == "sv", "continuous_channel"].eq(True).all()
    pairs = experiment[keys + cols].merge(
        reference[keys + cols],
        on=keys,
        how="outer",
        validate="one_to_one",
        suffixes=suffixes,
        indicator=True,
    )
    assert pairs.pop("_merge").eq("both").all()
    for field in ("valid", "max_obs", "mean_obs"):
        np.testing.assert_allclose(
            pairs[field + suffixes[0]], pairs[field + suffixes[1]], rtol=1e-9, atol=0
        )
    return pairs


def collect(panel, seed, workers):
    pairs = compare(panel, seed, workers, "identity", ("_instant", "_travel"))
    pairs["nse_gain"] = pairs.nse_travel - pairs.nse_instant
    pairs["bias_gain_pp"] = pairs.bias_pct_instant.abs() - pairs.bias_pct_travel.abs()
    pairs["absolute_lag_gain"] = pairs.lag_h_instant.abs() - pairs.lag_h_travel.abs()
    pairs["advance"] = pairs.lag_h_instant - pairs.lag_h_travel
    pairs.to_csv(
        HERE / f"transport_{panel}_{seed}.csv", index=False, float_format="%.10g"
    )


def summarize():
    data = pd.concat(
        [
            pd.read_csv(HERE / f"transport_{p}_{s}.csv", dtype={"gauge": str})
            for p, s in EXPERIMENTS
        ],
        ignore_index=True,
    )
    rows = []
    for scope, group in [("common", data[data.seed == 101]), ("all", data)]:
        for (part, mode), x in group.groupby(["period", "mode"]):
            assert x.nse_gain.notna().all()
            rows.append(
                {
                    "scope": scope,
                    "period": part,
                    "mode": mode,
                    "pairs": len(x),
                    "gauges": x.gauge.nunique(),
                    "lag_pairs": x.advance.count(),
                    "lag_instant": x.lag_h_instant.median(),
                    "lag_travel": x.lag_h_travel.median(),
                    "advance_h": x.advance.median(),
                    "earlier": (x.advance > 0).sum(),
                    "abs_lag_gain_h": x.absolute_lag_gain.median(),
                    "timing_better": (x.absolute_lag_gain > 0).sum(),
                    "timing_worse": (x.absolute_lag_gain < 0).sum(),
                    "nse_instant": x.nse_instant.median(),
                    "nse_travel": x.nse_travel.median(),
                    "nse_gain": x.nse_gain.median(),
                    "nse_better": (x.nse_gain > 0).sum(),
                    "bias_gain_pp": x.bias_gain_pp.median(),
                    "bias_better": (x.bias_gain_pp > 0).sum(),
                    "passed_instant": x.passed_instant.sum(),
                    "passed_travel": x.passed_travel.sum(),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "transport_summary.csv", index=False, float_format="%.10g")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--pair", choices=[f"{p}_{s}" for p, s in EXPERIMENTS])
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.pair:
        panel, seed = args.pair.split("_")
        collect(panel, int(seed), args.workers)
    else:
        summarize()
