"""Evaluate the same small change to travel responses on the disjoint panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain

import numpy as np
import pandas as pd
import torch
from controller_seeds import CACHE, one
from hydraulic_score import PLAN_DATA
from owp_archive import load_archive
from owp_regional import DROPOUT, Panel, RegionalStudy, recipe
from panels import HERE, OUT, PANELS, panel
from replay import log
from replay_updates import compare_inputs
from serial_channel import kernel

from neuralngen.distributed import training as tr

KNOWN, PROBES = PANELS["confirm"]


def fit():
    with ProcessPoolExecutor(max_workers=4) as pool:
        source = list(pool.map(load_archive, [PLAN_DATA["train"][g] for g in KNOWN]))
    for s in source:
        s.observed[:, s.test] = torch.nan
    (reference, old), _ = panel("confirm", "decade")
    compare_inputs(source, reference)
    torch.manual_seed(101)
    region = RegionalStudy(source, device="cuda", response_recipe=recipe())
    model = region.local
    model.network.dropout.p = DROPOUT
    curves = []
    for i, g in enumerate(KNOWN):
        item = torch.load(
            OUT / "setup" / f"{g}.pt", map_location="cpu", weights_only=True
        )
        assert item["case"] == region.signatures[i]
        assert item["factor"] == region.systems[i].channel.proposal_factor
        curves.append(item["curves"])
    updated = torch.cat(curves, 1)
    log("largest curve change", (updated - old).abs().sum(-1).max().item())
    task = Panel(region, updated)
    opt = torch.optim.Adam(model.parameters())
    records = []
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        for k in range(1, 15):
            stats = task.fit_pass(model, opt, k)
            assert stats["updates"] == 522
            records.append(stats)
            log("confirm", k, stats["mean_loss"], stats["seconds"])
    CACHE.mkdir(parents=True, exist_ok=True)
    tr._save(
        CACHE / "confirm_101.pt",
        {key: v.cpu() for key, v in model.state_dict().items()},
    )
    pd.DataFrame(records).to_csv(
        HERE / "controller_steps_confirm.csv", index=False, float_format="%.15g"
    )


def compare():
    kernel()
    # Schedule the slowest full hydraulic replay first.
    data = pd.read_csv(HERE / "budget_confirm_gauges.csv", dtype={"gauge": str})
    ref = data.query('clock=="decade" and mode=="sv"')
    order = (
        ref[ref.period != "fit"].sort_values("seconds", ascending=False).gauge.tolist()
    )
    assert sorted(order) == sorted(KNOWN + PROBES)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(
            chain.from_iterable(
                pool.map(partial(one, panel_name="confirm"), [(101, g) for g in order])
            )
        )
    keys = ["gauge", "period"]
    ref = ref.set_index(keys).sort_index()
    result = pd.DataFrame(rows).set_index(keys).sort_index()
    pd.testing.assert_index_equal(ref.index, result.index)
    assert len(result) == 33
    for col in ("nse", "bias_pct", "passed"):
        np.testing.assert_allclose(
            result[f"screen_new_{col}"], ref[col], rtol=1e-8, atol=1e-8
        )
    result.to_csv(HERE / "controller_confirm.csv", float_format="%.12g")
    print(result.groupby("period").median().round(4).T.to_string())
    print(result.groupby("period")[["screen_new_passed", "workflow_new_passed"]].sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    (compare if args.evaluate else fit)()
