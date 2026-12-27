"""Residual gradients through 120 hours of actual hydraulic storage and flow."""

import argparse
import csv
import time

import numpy as np
import torch
from directions import residuals
from events import HERE, OUT, Recorder, SaintVenant, forcing, sources

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def replay(ch, x, warm, obs):
    start = time.process_time()
    pulse = x.clone().requires_grad_()
    result = ch(pulse, warm, recompute=True)
    q = result.discharge[ch.terminal].sum(0)
    assert result.steps == len(ch.durations)
    attempts = len(ch.durations) + ch.retries
    error = q - torch.tensor(obs)
    loss = 0.5 * error.square().sum()
    loss.backward()
    assert 2 * result.steps == len(ch.durations)
    assert 2 * attempts == len(ch.durations) + ch.retries
    assert torch.isfinite(pulse.grad).all()
    return q.detach().numpy(), pulse.grad.numpy(), time.process_time() - start, attempts


def run(g, net, level="peak"):
    path = OUT / f"gradient_{g}_{level}.npz"
    if path.exists():
        return
    data = residuals(g, level, 10)
    assert data["valid"].all()
    x, index, _, _ = forcing(g, net, level)
    assert index == data["index"]
    warm = SaintVenant(net)(x[:, :192]).state
    variants = ("base", "safety995")
    order = variants if int(g[4:6]) % 2 else variants[::-1]
    results = {}
    for trial in order:
        factor = 1.0 if trial == "base" else TRAINING_CFL_FACTOR
        results[trial] = replay(
            Recorder(net, proposal_factor=factor), x[:, 192:], warm, data["observed"]
        )
    q0, a, t0, n0 = results["base"]
    q1, b, t1, n1 = results["safety995"]
    weight = data["weights"]
    u, v = a[:, 0], b[:, 0]
    fd = data["hydraulic"] @ data["residual"]
    weighted = weight @ u
    sign_flips = np.sign(u) != np.sign(v)
    meta = {
        "gauge": g,
        "level": level,
        "divides": len(net),
        "cpu_s": t0,
        "cpu995_s": t1,
        "attempts": n0,
        "attempts995": n1,
        "relative_gradient_l2_pct": 100 * np.linalg.norm(a - b) / np.linalg.norm(a),
        "cosine": np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)),
        "first_hour_l2_pct": 100 * np.linalg.norm(u - v) / np.linalg.norm(u),
        "first_hour_sign_changes": int(sign_flips.sum()),
        "flip_weight_pct": 100
        * np.dot(weight[sign_flips], np.abs(u[sign_flips]))
        / np.dot(weight, np.abs(u)),
        "first_hour_positive": int((u > 0).sum()),
        "first_hour_negative": int((u < 0).sum()),
        "base_direction": weighted,
        "candidate_direction": weight @ v,
        "paired10_direction": fd,
    }
    np.savez(
        path,
        q=q0,
        q995=q1,
        grad=a,
        grad995=b,
        divide=net.divide_ids,
        observed=data["observed"],
        residual=q0 - data["observed"],
        residual995=q1 - data["observed"],
        time=data["time"],
        index=index,
        **meta,
    )
    print(time.strftime("%H:%M:%S", time.gmtime()), g, meta, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+")
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    nets = sources()
    rows = []
    with (HERE / "directions.csv").open() as fh:
        complete = {
            r["gauge"]
            for r in csv.DictReader(fh)
            if r["level"] == "peak" and int(r["valid"]) == 120
        }
    i, n = args.part
    gauges = args.gauge or sorted(complete, key=lambda g: (-len(nets[g]), g))
    for g in gauges[i::n]:
        if args.collect:
            with np.load(OUT / f"gradient_{g}_peak.npz") as d:
                check = residuals(g, "peak", 10)
                assert int(d["index"]) == check["index"]
                for field in ("observed", "divide", "time"):
                    np.testing.assert_array_equal(d[field], check[field])
                for suf in ("", "995"):
                    assert d[f"grad{suf}"].shape == (len(nets[g]), 120)
                    np.testing.assert_array_equal(
                        d[f"residual{suf}"], d[f"q{suf}"] - d["observed"]
                    )
                row = {k: d[k].item() for k in d if d[k].ndim == 0}
                a, b = d["grad"], d["grad995"]
                changed = np.sign(a) != np.sign(b)
                row["total_inputs"] = int(a.size)
                row["different_signs"] = int(changed.sum())
                row["sign_change_absolute_share_pct"] = (
                    100 * np.abs(a[changed]).sum() / np.abs(a).sum()
                )
                row["max_abs_change_baseline"] = np.abs(a[changed]).max(initial=0)
                row["zero_divides"] = int((a == 0).all(axis=1).sum())
                weight = check["weights"]
                first = d["grad"][:, 0]
                row["opposing_weight_pct"] = (
                    100 * weight[first * row["base_direction"] < 0].sum()
                )
                row["opposing_effect_pct"] = 50 * (
                    1 - abs(weight @ first) / (weight @ np.abs(first))
                )
                rows.append(row)
        else:
            run(g, nets[g])
    if args.collect:
        with (HERE / "gradient_check.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
