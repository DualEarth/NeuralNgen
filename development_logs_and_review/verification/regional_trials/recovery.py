"""Can a shared LSTM recover unseen local rates from synthetic outlet signals?"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from time import monotonic

import numpy as np
import pandas as pd
import torch
from replay import log
from search import Trial, batches, initialize, one_pass, projection, rollout
from teacher import Scenario

from neuralngen.distributed import training as tr
from neuralngen.distributed.routing import SaintVenant, route_cuda_group


def prepare(scenario):
    studies, taps = scenario.cases()
    prepared = []
    for s in studies:
        g = s.camels_source["gauge_id"]
        with np.load(scenario.cache / f"{g}_outlet.npz") as labels:
            np.testing.assert_array_equal(
                labels["utc"], s.domain.times[: s.validation.stop].to_numpy()
            )
            obs = torch.full_like(s.observed, torch.nan)
            obs[0, : s.validation.stop] = torch.from_numpy(labels["q"])
            obs[:, : s.train.start] = torch.nan
            prepared.append(replace(s, observed=obs))
    return tuple(prepared), taps


def fit(studies, taps, seed, kind, device, passes, scenario):
    torch.manual_seed(seed)
    a = scenario.arrays(studies, taps, device)
    recipe = Trial(timing=kind)
    model = initialize(a, recipe, device)
    optim = torch.optim.Adam(model.parameters())
    rng = torch.Generator().manual_seed(seed + 701)
    op = projection(a, kind)
    batch = batches(a, recipe, model)
    start = monotonic()
    history = []
    for k in range(1, passes + 1):
        rate = recipe.rate * (
            0.05 + 0.95 * (1 + math.cos(math.pi * (k - 1) / passes)) / 2
        )
        for group in optim.param_groups:
            group["lr"] = rate
        history.append(
            {
                "iteration": k,
                "rate": rate,
                **one_pass(a, recipe, model, op, batch, optim, rng),
            }
        )
        if k % 20 == 0:
            log(
                "synthetic",
                seed,
                kind,
                k,
                round(history[-1]["loss"], 5),
                "s",
                round(monotonic() - start, 2),
            )
        if k in (1, passes // 4, passes // 2, passes):
            tr._save(
                scenario.cache / f"{kind}_{seed}_{k}.pt",
                {name: v.cpu() for name, v in model.state_dict().items()},
            )
    tr._write_csv(scenario.cache / f"{kind}_{seed}_passes.csv", pd.DataFrame(history))


def metric(y, x):
    y = y.astype(float)
    x = x.astype(float)
    return {
        "nse": 1 - ((x - y) ** 2).mean() / y.var(),
        "bias_pct": 100 * (x.sum() / y.sum() - 1),
        "rmse": np.sqrt(((x - y) ** 2).mean()),
    }


@torch.no_grad()
def evaluate(studies, taps, seed, kind, k, device, channels, scenario):
    # Local truth first enters here. Only outlet discharge was visible to fit().
    a = scenario.arrays(studies, taps, device)
    model = initialize(a, Trial(), device)
    model.load_state_dict(
        torch.load(
            scenario.cache / f"{kind}_{seed}_{k}.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    pred = rollout(a, model)[0].cpu().double()
    rows = []
    truth = []
    lat = []
    parts = pred.split([len(s.domain.network) for s in studies], dim=0)
    for s, depth in zip(studies, parts):
        g = s.camels_source["gauge_id"]
        with np.load(scenario.cache / f"{g}_teacher.npz") as z:
            np.testing.assert_array_equal(z["divide"], s.domain.network.divide_ids)
            truth.append(z["q"])
        lat.append(
            depth
            * (
                torch.tensor(s.domain.network.area_km2, dtype=torch.double)[:, None]
                / 3.6
            )
        )
    flows = np.empty((len(studies), a.end))
    if channels:
        states = [None] * len(studies)
        for cut in tr._chunks(0, a.end):
            out = route_cuda_group(
                channels, [lateral[:, cut] for lateral in lat], states
            )
            for i, (s, r) in enumerate(zip(studies, out)):
                states[i] = r.state
                flows[i, cut] = s.gauge_discharge(r.discharge)[0].numpy()
    for j, (s, depth, target) in enumerate(zip(studies, parts, truth)):
        net = s.domain.network
        for role, cut in [("fit", s.train), ("future", s.validation)]:
            meta = {
                "gauge": s.camels_source["gauge_id"],
                "period": role,
                "method": kind,
                "seed": seed,
                "pass_count": k,
            }
            for i, name in enumerate(net.divide_ids):
                rows.append(
                    {
                        **meta,
                        "location": name,
                        "level": "divide",
                        "area": net.area_km2[i],
                        **metric(target[i, cut], depth[i, cut].numpy()),
                    }
                )
            if channels:
                rows.append(
                    {
                        **meta,
                        "location": s.gauges[0].location_id,
                        "level": "gauge",
                        "area": s.gauges[0].area_km2,
                        **metric(s.observed[0, cut].numpy(), flows[j, cut]),
                    }
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--passes", type=int, default=100)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--spatial", action="store_true")
    args = p.parse_args()
    scenario = Scenario(args.spatial)
    torch.set_num_threads(1)
    studies, taps = prepare(scenario)
    channels = []
    for s in studies:
        ch = SaintVenant(s.domain.network)
        ch.prepare_cuda(torch.device(args.device))
        channels.append(ch)
    rows = []
    for seed in args.seeds:
        for kind in ("identity", "layers"):
            path = scenario.cache / f"{kind}_{seed}_{args.passes}.pt"
            if not path.exists():
                with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
                    fit(studies, taps, seed, kind, args.device, args.passes, scenario)
            log("score", kind, seed)
            for k in (1, args.passes // 4, args.passes // 2, args.passes):
                cache = scenario.cache / f"{kind}_{seed}_{k}_evaluation.csv"
                if cache.exists():
                    scores = pd.read_csv(cache, dtype={"gauge": str})
                else:
                    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
                        data = evaluate(
                            studies,
                            taps,
                            seed,
                            kind,
                            k,
                            args.device,
                            channels if k == args.passes else None,
                            scenario,
                        )
                    scores = pd.DataFrame(data)
                    tr._write_csv(cache, scores)
                rows.append(scores)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(scenario.table("recovery"), index=False, float_format="%.9g")
    print(
        df[df.pass_count == args.passes]
        .groupby(["seed", "period", "method", "level"])
        .agg(
            n=("location", "size"),
            median_nse=("nse", "median"),
            above_half=("nse", lambda x: (x >= 0.5).sum()),
            bias=("bias_pct", lambda x: x.abs().median()),
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
