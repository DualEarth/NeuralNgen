"""Nonlinear WY2012 checks of frozen pilots, independent of projection scoring.

Every local runoff input is generated once from a continuous recurrent state
in independent.py. A shorter warm-up may be used only for the channel. Validate
its effect independently against the original v10 GPU traces and two complete
pilot histories. No score here can change a screening checkpoint.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from time import monotonic

import numpy as np
import pandas as pd
import torch
from diagnose import PERIODS, score, summarize
from independent import restore, selected
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log, save
from serial_channel import SOURCE, kernel, route

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

PREFIX = 90 * 24
ROOT = OUT / "hydraulic"
PLAN_DATA = json.loads(PLAN.read_text())
HASH = hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def solve(net, depth, factor, start, folder, station):
    name = folder / f"{station}_{start}.npz"
    x = depth[:, start:]
    key = hashlib.sha256(x.tobytes()).hexdigest()
    if not name.exists():
        now = monotonic()
        q, audit = route(net, x, check=False, proposal_factor=factor)
        q *= sum(net.area_km2) / 3.6
        save(
            name,
            q=q,
            key=key,
            seconds=monotonic() - now,
            divides=np.array(net.divide_ids),
            **audit,
        )
    with np.load(name) as f:
        assert f["key"] == key and f["solver_hash"] == HASH
        assert f["proposal_factor"] == factor
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        q = f["q"]
        assert q.shape == (len(x.T),)
        audit = {
            k: float(f[k])
            for k in ["max_balance_m3", "max_hour_steps", "seconds", "proposal_factor"]
        }
    return q, audit


def comparison(q, ref):
    return {
        "max_diff_cms": np.max(np.abs(q - ref)),
        "l1_pct": 100 * np.abs(q - ref).sum() / ref.sum(),
    }


def check_original(g):
    study, _ = panel_case(PLAN_DATA["train"][g], g, "short")
    net = study.domain.network
    base = OUT.parent / "e3"
    with np.load(base / f"{g}_reference.npz") as f, np.load(base / f"{g}.npz") as d:
        assert f["digest"] == d["digest"]
        np.testing.assert_array_equal(net.divide_ids, f["divide"])
        depth = f["local"]
        reference = d["q"]
    period = PERIODS["validation"]
    assert study.validation == period
    results = []
    for first in [0, period.start - PREFIX]:
        q, audit = solve(net, depth, 1.0, first, ROOT / "check", g)
        if first == 0:
            np.testing.assert_allclose(reference, q, rtol=1e-7, atol=1e-8)
        result = comparison(q[period.start - first :], reference[period])
        log("check", g, first, result, round(audit["seconds"], 2))
        results.append({"gauge": g, "first": first, **result, **audit})
    return results


def one(job):
    name, number, digest, g, full = job
    trial = OUT / name
    cfg = json.loads((trial / "config.json").read_text())
    training = g in cfg["source"]
    clock = cfg["clock"] if training else "short"
    study, _ = panel_case(PLAN_DATA["train"][g], g, clock)
    folder = ROOT / f"{name}_{number}"
    with np.load(trial / f"external{number}/{g}.npz") as f:
        assert f["gauge"] == g and f["digest"] == digest
        assert f["start"] == study.domain.times[0].isoformat()
        np.testing.assert_array_equal(f["divides"], study.domain.network.divide_ids)
        assert f["split"] == study.validation.start
        depth = f["local"]
        mc = f["q"]
        assert depth.shape[1] == study.validation.stop
    split = study.validation.start
    results = []
    first = split - PREFIX
    forecast, audit = solve(
        study.domain.network, depth, TRAINING_CFL_FACTOR, first, folder, g
    )
    forecast = forecast[PREFIX:]
    check = {}
    if full:
        q, stats = solve(study.domain.network, depth, TRAINING_CFL_FACTOR, 0, folder, g)
        check = {f"spin_{k}": v for k, v in comparison(forecast, q[split:]).items()}
        forecast, audit = q[split:], stats
    parts = [("future" if training else "probe", study.validation, forecast)]
    if training and full:
        parts.append(("fit", study.train, q[study.train]))
    for label, cut, output in parts:
        obs = study.observed[0, cut].numpy()
        results.append(
            {
                "name": name,
                "pass_count": number,
                "gauge": g,
                "period": label,
                "continuous_channel": full,
                **score(obs, output),
                **audit,
                **comparison(output, mc[cut]),
                **check,
            }
        )
    log(name, g, "s", round(audit["seconds"], 2), check)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    kernel()
    with ThreadPoolExecutor(args.workers) as pool:
        if args.verify:
            checks = pool.map(check_original, PANELS["pilot"][0])
            pd.DataFrame(chain.from_iterable(checks)).to_csv(
                HERE / "sv_check.csv", index=False, float_format="%.10g"
            )
        for name in args.names:
            n = selected(name)
            model = restore(OUT / name / f"pass{n}.pt")
            a, b = PANELS[name.split("_")[0]]
            jobs = [(name, n, model.digest().hex(), g, args.full) for g in a + b]
            rows = chain.from_iterable(pool.map(one, jobs))
            table = pd.DataFrame(rows)
            table.to_csv(
                ROOT / f"{name}_{n}/scores.csv", index=False, float_format="%.12g"
            )
    files = sorted(ROOT.glob("*/scores.csv"))
    if files:
        data = pd.concat([pd.read_csv(f, dtype={"gauge": str}) for f in files])
        data.to_csv(HERE / "sv_gauges.csv", index=False, float_format="%.10g")
        summary = summarize(
            data, ["name", "pass_count", "period", "continuous_channel"]
        )
        summary.to_csv(HERE / "sv_summary.csv", index=False, float_format="%.10g")
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
