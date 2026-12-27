"""Describe actual timing variability among travel-trained development seeds."""

import argparse
import json
from time import monotonic

import pandas as pd
import torch
from measure import compare_real, simulate, trace
from pulses import anchors, response, student_branches
from signals import match_peaks
from timing_data import EXPERIMENT, HERE, REAL_CUT, SOURCES, load_weights, read


def path(seed):
    baseline = EXPERIMENT / "pilot_decade_carried_101_14"
    ref = json.loads((baseline / "config.json").read_text())
    trial = EXPERIMENT / f"pilot_decade_carried_{seed}_14"
    config = json.loads((trial / "config.json").read_text())
    assert config == dict(ref, seed=seed) and config["recipe"]["timing"] == "layers"
    assert tuple(config["source"]) == SOURCES
    return trial / "pass14.pt"


def single(seed):
    start = monotonic()
    weights = path(seed)
    model = load_weights(weights)
    cases = read("real")
    events = {c.gauge: anchors(c, True) for c in cases}
    student = student_branches(cases, model, events, REAL_CUT.stop)
    print(seed, "inference", round(monotonic() - start, 1), flush=True)
    scores, pulse, audit = [], [], []
    for c in cases:
        g = c.gauge
        loc, changed, err = student[g]
        records, log = simulate(c, {"layers": loc})
        q = records["layers"]
        check = compare_real(c, q, model, weights, 14)
        audit.append({**log[0], **check, "max_branch_diff_mm_h": err})
        obs = c.outlet[REAL_CUT]
        peaks = match_peaks(obs)
        for channel in ("direct", "projection", "nonlinear", "mc5"):
            record = {"gauge": g, "method": "layers_" + channel, "seed": seed}
            trace(
                obs, peaks, None, q[channel][REAL_CUT], record, scores, None, None, 36
            )
        for info, values in zip(events[g], changed):
            t = info["hour"]
            delta = c.direct(values - loc[:, t : t + values.shape[1]])
            pulse.append(
                {
                    **info,
                    "seed": seed,
                    "method": "layers",
                    "level": "pooled",
                    **response(delta),
                }
            )
        print(seed, g, round(monotonic() - start, 1), flush=True)
    for name, table in (("outlet", scores), ("pulses", pulse), ("checks", audit)):
        pd.DataFrame(table).to_csv(
            HERE / f"real_seed_{seed}_{name}.csv", index=False, float_format="%.10g"
        )


def summarize(seeds):
    def load(name):
        return pd.read_csv(HERE / f"real_{name}.csv", dtype={"gauge": str})

    baseline = load("101_14_timing").query("level=='outlet'").copy()
    all_outlet = pd.concat([baseline] + [load(f"seed_{k}_outlet") for k in seeds])
    pulses = load("101_14_pulses").assign(seed=101)
    all_pulses = pd.concat([pulses] + [load(f"seed_{k}_pulses") for k in seeds])
    rows = []

    def contrasts(a, kind):
        for metric in a.columns:
            d = a[metric]
            for g, subset in d.groupby(level="gauge"):
                layered = subset.loc[(g, "layers")].sort_index()
                assert len(layered) == len(seeds) + 1
                identity = subset.loc[(g, "identity", 101)]
                values = layered.to_numpy()
                rows.append(
                    {
                        "gauge": g,
                        "series": kind,
                        "metric": metric,
                        "identity_101": identity,
                        **{f"layered_{seed}": value for seed, value in layered.items()},
                        "identity_minus_layered_101": identity - layered.loc[101],
                        "layered_range": values.max() - values.min(),
                        "identity_vs_layered_max": identity - values.max(),
                        "identity_vs_layered_min": identity - values.min(),
                    }
                )

    pulse = all_pulses.groupby(["gauge", "method", "seed"])[
        ["peak_h", "half_h", "centroid_h", "net_mm"]
    ].median()
    contrasts(pulse, "pulse")
    all_outlet[["method", "channel"]] = all_outlet.method.str.split("_", expand=True)
    for channel, d in all_outlet.groupby("channel"):
        subset = d.set_index(["gauge", "method", "seed"])[
            [
                "nse",
                "flow_lag_h",
                "rise_lag_h",
                "peak_lag_h",
                "peak_ratio",
                "concentration_ratio",
            ]
        ].sort_index()
        contrasts(subset, channel)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "real_seed_context.csv", index=False, float_format="%.10g")
    print(
        table.query("metric in ['flow_lag_h','peak_h','half_h','nse']")
        .groupby(["series", "metric"])
        .median(numeric_only=True)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compute", type=int, nargs="*", default=[])
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    for seed in args.compute:
        single(seed)
    if args.report:
        summarize([211, 353])
