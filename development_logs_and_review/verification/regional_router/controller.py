"""Compare one selected proposal with its archived reference on 41 sources."""

import argparse
import csv
import time

import numpy as np
import torch
from events import (
    GAUGES,
    HERE,
    OUT,
    Recorder,
    SaintVenant,
    sources,
    storm,
    time_summary,
)
from substeps import Proposal
from summarize import differences

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def simulate(g, net, reverse, verify=False):
    path = OUT / f"controller_{g}.npz"
    if path.exists() and not verify:
        return
    x, _, times = storm(g, net)
    warm = SaintVenant(net)(x[:, :192]).state
    runs = {}
    for variant in ("safety995", "base") if reverse else ("base", "safety995"):
        if verify:
            factor = 1.0 if variant == "base" else TRAINING_CFL_FACTOR
            ch = Recorder(net, proposal_factor=factor)
        else:
            ch = Proposal(net, variant)
        start = time.process_time()
        result = ch(x[:, 192:], warm)
        cpu = time.process_time() - start
        info = time_summary(ch, result, 120)
        q = result.discharge[ch.terminal].sum(0).numpy()
        z = x[:, 192:204].clone().requires_grad_()
        partial = ch(z, warm, recompute=True)
        partial.discharge[ch.terminal].sum().backward()
        runs[variant] = q, z.grad.numpy(), cpu, info
    a, u, ta, original = runs["base"]
    b, v, tb, revised = runs["safety995"]
    assert np.isfinite(u).all() and np.isfinite(v).all()
    meta = {
        "gauge": g,
        "utc": str(times[192])[:19],
        "baseline_first": int(not reverse),
        "base_cpu_s": ta,
        "candidate_cpu_s": tb,
        "n_old": original["steps"],
        "n_new": revised["steps"],
        "rejected_old": original["retries"],
        "rejected_new": revised["retries"],
        "max_cfl": revised["cfl_max"],
        "max_error_m3": revised["balance_m3"],
        "gradient_l2_pct": 100 * np.linalg.norm(u - v) / np.linalg.norm(u),
        "gradient_max_abs": np.abs(u - v).max(),
        "gradient_cosine": np.sum(u * v) / (np.linalg.norm(u) * np.linalg.norm(v)),
        **differences(b, a),
    }
    if verify:
        with np.load(path) as archive:
            for key, value in (("q", a), ("q995", b), ("grad", u), ("grad995", v)):
                np.testing.assert_array_equal(archive[key], value)
            for key in ("n_old", "n_new", "rejected_old", "rejected_new"):
                assert int(archive[key]) == meta[key]
    else:
        np.savez(path, q=a, q995=b, grad=u, grad995=v, **meta)
    print(
        time.strftime("%H:%M:%S", time.gmtime()),
        g,
        f"time={ta:.1f} vs {tb:.1f}",
        f"relative gradient error={meta['gradient_l2_pct']:.6g}%",
        flush=True,
    )


def collect(nets):
    rows = []
    for g in nets:
        with np.load(OUT / f"controller_{g}.npz") as d:
            entry = {key: d[key].item() for key in d if d[key].ndim == 0}
            work = (entry["n_new"] + entry["rejected_new"]) / (
                entry["n_old"] + entry["rejected_old"]
            )
            entry["avoided_trials_pct"] = 100 * (1 - work)
            rows.append(entry)
    with (HERE / "controller.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    i, n = args.part
    nets = sources()
    if args.verify:
        for g in GAUGES:
            simulate(g, nets[g], False, verify=True)
    elif args.collect:
        collect(nets)
    else:
        order = sorted(nets, key=lambda g: -len(nets[g]))
        for j in range(len(order) // n + 1):
            k = j * n + (i if j % 2 == 0 else n - 1 - i)
            if k < len(order):
                g = order[k]
                simulate(g, nets[g], k % 2)
