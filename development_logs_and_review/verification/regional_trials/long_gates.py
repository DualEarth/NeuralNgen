"""Test slower initial forget gates with equal history, update count and routing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import pandas as pd
import torch
from panels import HERE, OUT, PANELS
from retention import compare as reset_test
from transport_effect import EXPERIMENTS, compare


def collect(panel, seed, workers):
    pairs = compare(panel, seed, workers, "slow", ("_slow", "_default"))
    pairs["nse_gain_slow"] = pairs.nse_slow - pairs.nse_default
    pairs["bias_gain_slow_pp"] = (
        pairs.bias_pct_default.abs() - pairs.bias_pct_slow.abs()
    )
    pairs.to_csv(HERE / f"gates_{panel}_{seed}.csv", index=False, float_format="%.10g")

    tasks = []
    for recipe in ["carried", "slow"]:
        key = f"{panel}_decade_{recipe}_{seed}_14"
        for gauge in PANELS[panel][0]:
            tasks.append((key, 14, OUT / key / f"external14/{gauge}.npz"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frame = pd.DataFrame(chain.from_iterable(pool.map(reset_test, tasks)))
    frame["seed"] = seed
    frame["panel"] = panel
    frame["slow"] = frame.name.str.contains("_slow_")
    assert len(frame) == 8 * len(tasks)
    frame.to_csv(
        HERE / f"retained_{panel}_{seed}.csv", index=False, float_format="%.9g"
    )


def merged(tag):
    return pd.concat(
        [
            pd.read_csv(HERE / f"{tag}_{p}_{s}.csv", dtype={"gauge": str})
            for p, s in EXPERIMENTS
        ],
        ignore_index=True,
    )


def summarize():
    pairs, reset = merged("gates"), merged("retained")
    aggregate, memory = [], []
    for scope in ("common", "all"):
        scores = pairs if scope == "all" else pairs[pairs.seed == 101]
        change = reset if scope == "all" else reset[reset.seed == 101]
        stats = scores.groupby(["mode", "period"]).agg(
            pairs=("gauge", "size"),
            gauges=("gauge", "nunique"),
            slow=("nse_slow", "median"),
            default=("nse_default", "median"),
            gain=("nse_gain_slow", "median"),
            nse_better=("nse_gain_slow", lambda x: (x > 0).sum()),
            bias_better=("bias_gain_slow_pp", lambda x: (x > 0).sum()),
            slow_pass=("passed_slow", "sum"),
            default_pass=("passed_default", "sum"),
        )
        summary = change.groupby(["slow", "start_day"]).agg(
            pairs=("gauge", "size"),
            gauges=("gauge", "nunique"),
            median_rms_pct=("area_rms_pct", "median"),
            max_rms_pct=("area_rms_pct", "max"),
            median_local_pct=("local_rms_pct", "median"),
            above_1pct=("area_rms_pct", lambda x: (x > 1).sum()),
        )
        aggregate.append(stats.reset_index().assign(scope=scope))
        memory.append(summary.reset_index().assign(scope=scope))
    for tag, parts in (("gates", aggregate), ("retained", memory)):
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(HERE / f"{tag}_summary.csv", index=False, float_format="%.9g")
        print(df.round(4).to_string(index=False))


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
