"""Check sensitivity of the paired discharge response to spin-up and input step."""

import argparse
import csv
import time

import numpy as np
import torch
from directions import residuals
from events import GAUGES, HERE, OUT, forcing, sources
from response import case, paired

SLOW = (
    "02296500",
    "02297310",
    "02472000",
    "02350900",
    "03346000",
    "02361000",
    "04213000",
)


def long_case(g, level):
    return OUT / f"long_{g}_{level}.npz"


def warm(g, net, level):
    path = long_case(g, level)
    if path.exists():
        return
    x, index, _, _ = forcing(g, net, level, warm=744)
    result = paired(net, x, 10, 744)
    np.savez(path, index=index, **result)
    print(time.strftime("%H:%M:%S", time.gmtime()), g, level, flush=True)


def evaluate(g, level, test):
    path = long_case(g, level) if test == "long" else case(g, level, 5)
    original = residuals(g, level, 10)
    with np.load(path) as d:
        assert int(d["index"]) == original["index"]
        valid = original["valid"]
        mid = 0.5 * (d["plus_m3s"] + d["minus_m3s"])
        base = original["routed_midpoint"]
        ref = original["hydraulic"]
        candidate = d["taps"]
        default_gain = original["residual"][valid] @ ref[valid]
        changed_gain = (mid[valid] - original["observed"][valid]) @ candidate[valid]
        return {
            "gauge": g,
            "level": level,
            "test": test,
            "valid": int(valid.sum()),
            "relative_q_l1_pct": 100 * np.abs(mid - base).sum() / base.sum(),
            "response_l1": np.abs(candidate - ref).sum(),
            "centroid_change_h": np.arange(120)
            @ (candidate / candidate.sum() - ref / ref.sum()),
            "baseline_direction": default_gain,
            "new_direction": changed_gain,
            "sign_change": int(default_gain * changed_gain < 0),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+", default=SLOW)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    nets = sources()
    if args.collect:
        rows = [
            evaluate(g, level, t)
            for t, sites in (("long", SLOW), ("half", GAUGES))
            for g in sites
            for level in ("peak", "typical")
        ]
        with (HERE / "sensitivity.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    else:
        for g in args.gauge:
            for level in ("peak", "typical"):
                warm(g, nets[g], level)
