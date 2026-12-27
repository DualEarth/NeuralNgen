"""Measure the channel response to local perturbations at fixed reference flows."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from replay import OUT, PLAN, log, save

from neuralngen.distributed.data import load_routing_domain
from neuralngen.distributed.routing import SaintVenant

HERE = Path(__file__).resolve().parent
RATES = (0.1, 0.01, 1.0)
HORIZON = 336


def response(ch, area, rate, horizon=HORIZON):
    # One reverse sweep provides all divide-by-lag derivatives at equilibrium.
    uniform = area[:, None] * rate / 3.6
    state = None
    for block in range(1, 13):
        with torch.no_grad():
            result = ch(uniform.repeat(1, 72), state)
            state = result.state
            ratio = result.discharge[ch.terminal, -12:].sum(0) / uniform.sum()
            error = float((ratio - 1).abs().max())
        if error < 1.0e-6:
            break
    lateral = uniform.repeat(1, horizon).requires_grad_()
    sol = ch(lateral, state)
    gauge = sol.discharge[ch.terminal].sum(0)
    (grad,) = torch.autograd.grad(gauge[-1], lateral)
    return grad.flip(-1).numpy(), 72 * block, error


def info(g, rate, grad, warm, err, area):
    p = grad.clip(0)
    z = p.sum(1)
    lag = (p @ np.arange(p.shape[1])) / z
    return dict(
        gauge=g,
        rate=rate,
        divides=len(grad),
        warmup_h=int(warm),
        warm_error=float(err),
        min_response=grad.sum(1).min(),
        max_response=grad.sum(1).max(),
        max_negative=(-grad).clip(0).sum(1).max(),
        min_lag=lag.min(),
        mean_lag=area @ lag / area.sum(),
        max_lag=lag.max(),
        **{f"max_after_{h}": (p[:, h:].sum(1) / z).max() for h in (48, 96, 168, 288)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", nargs="+", type=float, default=RATES)
    args = parser.parse_args()
    train = json.loads(PLAN.read_text())["train"]
    torch.set_num_threads(1)
    rows = []
    channels = {}
    for rate in args.rates:
        for g, path in train.items():
            net = load_routing_domain(path).network
            area = np.asarray(net.area_km2, dtype=np.float64)
            dest = OUT / f"tangents/{rate:g}/{g}.npz"
            if not dest.exists():
                t0 = time.monotonic()
                if g not in channels:
                    ch = SaintVenant(net)
                    ch.prepare_cuda(torch.device("cuda:0"))
                    channels[g] = ch
                grad, warm, err = response(channels[g], torch.tensor(area), rate)
                save(
                    dest,
                    grad=grad,
                    rate=rate,
                    gauge=g,
                    area=area,
                    divide=np.array(net.divide_ids),
                    warmup_h=warm,
                    warm_error=err,
                )
                log(
                    g,
                    rate,
                    "s",
                    round(time.monotonic() - t0, 2),
                    "warm",
                    warm,
                    float(err),
                    "mass",
                    grad.sum(1).min(),
                    grad.sum(1).max(),
                )
            with np.load(dest) as data:
                assert (
                    (data["area"] == area).all()
                    and (data["divide"] == net.divide_ids).all()
                    and data["rate"] == rate
                )
                rows.append(
                    info(
                        g,
                        rate,
                        data["grad"],
                        data["warmup_h"],
                        data["warm_error"],
                        area,
                    )
                )
        pd.DataFrame(rows).to_csv(
            HERE / "tangents.csv", index=False, float_format="%.9g"
        )
        log("complete", rate)


if __name__ == "__main__":
    main()
