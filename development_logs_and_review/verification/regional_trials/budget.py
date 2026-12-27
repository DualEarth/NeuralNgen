"""Frozen endpoints of paired short and long pilots with matched update budgets.

Apply all three seeds to both arms. The end of the optimization schedule is
fixed before examining any validation scores. Generate the entire nonlinear
and comparison channel histories, with a common probe start date.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import summarize
from hydraulic_score import one
from independent import restore, run
from panels import HERE, OUT, PANELS
from replay import log


def check(job):
    name, step, g = job
    fields = name.split("_")
    head = {"seed": int(fields[-2]), "clock": fields[1], "panel": fields[0]}
    q = run(job)
    digest = restore(OUT / name / f"pass{step}.pt").digest().hex()
    routed = one((name, step, digest, g, True))
    for row in q:
        assert row["digest"] == digest
    a = [{**row, "mode": "sv"} for row in routed]
    return [{**head, **row} for row in a + q]


def describe(df):
    # For paired changes, only use the same WY2012 hours at each gauge.
    records = []
    paired = df[df.period != "fit"]
    keys = ["panel", "period", "mode", "seed", "gauge"]
    x = paired[paired.clock == "short"].set_index(keys).sort_index()
    y = paired[paired.clock == "decade"].set_index(keys).sort_index()
    assert x.index.is_unique and x.index.equals(y.index)
    for field in ["valid", "mean_obs", "max_obs"]:
        np.testing.assert_array_equal(x[field], y[field])
    d = pd.DataFrame(
        {
            "nse_short": x.nse,
            "nse_decade": y.nse,
            "change_nse": y.nse - x.nse,
            "change_nnse": 1 / (2 - y.nse) - 1 / (2 - x.nse),
            "change_abs_bias_pct": y.bias_pct.abs() - x.bias_pct.abs(),
            "short_pass": x.passed,
            "long_pass": y.passed,
        }
    ).reset_index()
    strata = pd.read_csv(
        HERE.parent / "regional_inputs/regimes.csv", dtype={"gauge": str}
    )
    groups = strata[strata.pass_count == 162].set_index("gauge").q_over_p_group
    d["group"] = d.gauge.map(groups)
    assert d.group.notna().all()
    for (panel, period, mode), rows in d.groupby(["panel", "period", "mode"]):
        for group in ["all", "low", "middle", "high"]:
            chunk = rows if group == "all" else rows[rows.group == group]
            if chunk.empty:
                continue
            records.append(
                {
                    "panel": panel,
                    "period": period,
                    "mode": mode,
                    "group": group,
                    "seeds": chunk.seed.nunique(),
                    "basins": chunk.gauge.nunique(),
                    "pairs": len(chunk),
                    "nse_better": int((chunk.change_nse > 0).sum()),
                    "median_nse_change": chunk.change_nse.median(),
                    "mean_nnse_change": chunk.change_nnse.mean(),
                    "bias_better": int((chunk.change_abs_bias_pct < 0).sum()),
                    "median_abs_bias_change": chunk.change_abs_bias_pct.median(),
                    "short_passed": chunk.short_pass.sum(),
                    "long_passed": chunk.long_pass.sum(),
                }
            )
    return d, pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", choices=tuple(PANELS), default="pilot")
    p.add_argument("--workers", type=int, default=4)
    opts = p.parse_args()
    torch.set_num_threads(1)
    seeds = (101, 211, 353) if opts.panel == "pilot" else (101,)
    gauges, other = PANELS[opts.panel]
    frames = []
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        for seed in seeds:
            for key, n in [("short", 51), ("decade", 14)]:
                name = f"{opts.panel}_{key}_carried_{seed}_{n}"
                folder = OUT / name
                assert (folder / "done").is_file()
                steps = pd.read_csv(folder / "passes.csv")
                assert steps.pass_count.tolist() == list(range(1, n + 1))
                jobs = [(name, n, g) for g in gauges + other]
                log("start", name)
                frame = pd.DataFrame(chain.from_iterable(pool.map(check, jobs)))
                assert len(frame) == 3 * (2 * len(gauges) + len(other))
                frames.append(frame.assign(updates=int(steps.updates.sum())))
    results = pd.concat(frames, ignore_index=True)
    comparison, aggregate = describe(results)
    stats = summarize(results, ["panel", "seed", "clock", "updates", "period", "mode"])
    for tag, data in [
        ("gauges", results),
        ("pairs", comparison),
        ("aggregate", aggregate),
        ("summary", stats),
    ]:
        data.to_csv(
            HERE / f"budget_{opts.panel}_{tag}.csv", index=False, float_format="%.10g"
        )
    print(stats[stats["mode"] == "sv"].round(3).iloc[:, :11].to_string(index=False))
    print(aggregate[aggregate["mode"] == "sv"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
