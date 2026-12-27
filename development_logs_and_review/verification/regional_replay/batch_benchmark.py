"""Measure validation batching cost without changing individual channel clocks."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from diagnose import HERE, SCRATCH, VERSION
from replay import PLAN, log

from neuralngen.distributed.data import load_routing_domain
from neuralngen.distributed.routing import (
    TRAINING_CFL_FACTOR,
    SaintVenant,
    route_cuda_group,
)


def inputs(device):
    cases = json.loads(PLAN.read_text())["train"]
    info = json.loads((VERSION / "study.json").read_text())["basins"]
    assert list(cases) == [s["camels_hourly"]["gauge_id"] for s in info]
    nets = []
    lat = []
    for (g, case), station in zip(cases.items(), info):
        net = load_routing_domain(case).network
        with np.load(SCRATCH / f"e3/{g}_reference.npz") as d:
            assert station["case_signature"] == d["signature"]
            np.testing.assert_array_equal(d["divide"], net.divide_ids)
            x = d["local"].astype(np.float64) * np.array(net.area_km2)[:, None] / 3.6
        ch = SaintVenant(net, proposal_factor=TRAINING_CFL_FACTOR)
        ch.prepare_cuda(device)
        nets.append(ch)
        lat.append(torch.from_numpy(x))
    return nets, lat


def partitions(channels, limit):
    first = cells = 0
    for j, c in enumerate(channels):
        n = c.dx.numel()
        if j > first and (j - first >= limit or (limit == 8 and cells + n > 4096)):
            yield slice(first, j)
            first = j
            cells = 0
        cells += n
    yield slice(first, len(channels))


def run(ch, x, limit):
    groups = list(partitions(ch, limit))
    q = []
    steps = []
    residual = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for group in groups:
        r = route_cuda_group(ch[group], x[group], [None] * len(ch[group]))
        for channel, output in zip(ch[group], r):
            q.append(output.discharge[channel.terminal].sum(0).numpy())
            steps.append(output.steps)
            residual.append(output.residual.abs().max().item())
    torch.cuda.synchronize()
    stats = {
        "size": limit,
        "groups": len(groups),
        "hours": x[0].shape[1],
        "seconds": time.monotonic() - start,
        "steps": sum(steps),
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "max_abs_m3": max(residual),
    }
    return np.array(q), stats


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ch, x = inputs(torch.device(args.device))
    # Every route sees identical hydraulic data, independent of scheduling.
    rows = []
    run(ch, [q[:, :6] for q in x], 14)
    for pattern, order in (
        ("peak", [8, 14, 41]),
        ("winter", [41, 8, 14]),
        ("summer", [14, 41, 8]),
    ):
        inputs_week = []
        for rate in x:
            if pattern == "peak":
                i = 744 + int(rate[:, 744:24648].sum(0).argmax()) - 72
            elif pattern == "winter":
                i = 26_000
            else:
                i = 31_000
            inputs_week.append(rate[:, i : i + 168])
        baseline = None
        for limit in order:
            out, stats = run(ch, inputs_week, limit)
            if baseline is None:
                baseline = out
            np.testing.assert_array_equal(out, baseline)
            log(pattern, stats)
            rows.append({"period": pattern, **stats})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "batch_benchmark.csv", index=False, float_format="%.10g")
    print(df.groupby("size").seconds.sum())


if __name__ == "__main__":
    main()
