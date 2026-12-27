"""Repeat the paired CPU pilot under matched gradient arithmetic and dropout."""

import argparse
import math
from time import monotonic

import numpy as np
import pandas as pd
import torch
from joint import CONTEXT, OUT, RATE, WIDTH, Data, assign, checks, closest_step, flatten

from neuralngen.distributed.data import new_regional_model

PASSES = 4


def single(model, params, d, cut, state):
    """Return one gradient row per disjoint gauge plus the new carried state."""
    nxt = tuple(torch.empty_like(t) for t in state)
    g = np.zeros((len(d.gauges), sum(p.numel() for p in params)))
    loss = np.zeros(len(d.gauges))
    n = d.labels[:, cut].isfinite().sum(1).numpy()
    dry = np.zeros(len(d.gauges), dtype=bool)
    i, j = cut.start, cut.stop
    for k, idx in enumerate(d.index):
        a = d.attr[idx]
        incoming = tuple(s[:, idx].contiguous() for s in state)
        x, h = model(d.weather[idx, i - CONTEXT : j - CONTEXT], a, incoming)
        for t1, t2 in zip(nxt, h):
            t1[:, idx] = t2.detach()
        z, _ = model(d.weather[idx, j - CONTEXT : j], a, h)
        dry[k] = bool((z[:, -WIDTH:] == 0).all())
        if not n[k]:
            continue
        q = d.single[k](torch.cat([x, z], 1), WIDTH)[0]
        y = d.labels[k, cut]
        r = (q - y).masked_fill(~y.isfinite(), 0) / d.scale[k]
        value = len(d.w) * r.square().sum() / d.count[k] / len(d.gauges)
        g[k] = flatten(torch.autograd.grad(value, params)).numpy()
        loss[k] = float(value.detach())
    return g, n, nxt, loss.sum(), int(dry.sum())


def move(opt, params, G, n, mode):
    opt.zero_grad(set_to_none=True)
    assert np.any(n)
    prior = flatten(params)
    total = torch.from_numpy(G.sum(0)).float()
    offset = 0
    for p in params:
        p.grad = total[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    assert offset == len(total)
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    opt.step()
    raw = flatten(params)
    delta = (prior.double() - raw.double()).numpy()
    norms = np.linalg.norm(G, axis=1)
    support = (norms > max(1.0e-12, 1.0e-7 * norms.max())) & (n >= WIDTH // 2)
    descent_adam = (G[support] @ delta) > 0
    if mode == "projected":
        step, _, _ = closest_step(G[support], delta)
        assign(params, (prior.double() - torch.from_numpy(step)).float())
    applied = (prior.double() - flatten(params).double()).numpy()
    descent_final = (G[support] @ applied) > 0
    return {
        "grad_norm": norm,
        "delta_norm": np.linalg.norm(applied),
        "eligible": int(support.sum()),
        "adam_first": int(descent_adam.sum()),
        "applied_first": int(descent_final.sum()),
    }


def token():
    """Draw from a copy of the current CPU stream for matched-mask checks."""
    rng = torch.Generator()
    rng.set_state(torch.get_rng_state())
    return int(torch.randint(0, 2**61, (), generator=rng))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["adam", "projected"])
    p.add_argument("seed", type=int)
    p.add_argument("dropout", choices=[0, 10], type=int)
    opts = p.parse_args()
    begin = monotonic()
    torch.set_num_threads(1)
    checks()
    d = Data(True)
    idx = torch.cat(d.index)
    assert torch.equal(idx, torch.arange(len(d.weather)))
    torch.random.default_generator.manual_seed(opts.seed)
    model = new_regional_model(d.studies)
    model.network.dropout.p = opts.dropout / 100
    params = tuple(model.parameters())
    opt = torch.optim.Adam(params, lr=RATE)
    meta = vars(opts)
    history = []
    evaluations = []
    print(opts)
    for number in range(1, PASSES + 1):
        phase = (1 + math.cos(math.pi * (number - 1) / PASSES)) / 2
        rate = RATE * (0.05 + 0.95 * phase)
        for group in opt.param_groups:
            group["lr"] = rate
        state = d.prefix(model, d.p.start - CONTEXT)
        model.train()
        for k, cut in enumerate(d.w, 1):
            g, n, state, loss, dry = single(model, params, d, cut, state)
            change = move(opt, params, g, n, opts.mode)
            info = {
                **meta,
                "epoch": number,
                "week": k,
                "rate": rate,
                "loss": loss,
                "dry": dry,
                **change,
                "rng": token(),
            }
            history.append(info)
            if k in (1, 13, 26, 39, 52):
                print(
                    number,
                    k,
                    round(loss, 5),
                    dry,
                    change["eligible"],
                    round(monotonic() - begin, 1),
                    flush=True,
                )
        if number in (1, PASSES):
            scores = d.metrics(model)
            evaluations.extend({**meta, "epoch": number, **r} for r in scores)
            print(
                pd.DataFrame(scores)
                .groupby("period")
                .agg(
                    loss=("loss", "mean"),
                    nse=("nse", "median"),
                    passed=("passed", "sum"),
                ),
                flush=True,
            )
    for label, rows in [("weeks", history), ("frozen", evaluations)]:
        p = OUT / f"repeat_{opts.mode}_{opts.seed}_{opts.dropout}_{label}.csv.gz"
        pd.DataFrame(rows).to_csv(
            p,
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
