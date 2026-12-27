"""Replicate response sensitivity at the two remaining pilot seeds.

The final iterate is determined before any measurements of predictive skill.
No formal test stations or dates are used in this experiment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import PLAN_DATA, ROOT, solve
from independent import predict, restore
from owp_regional import DROPOUT, Panel, RegionalStudy, recipe
from panels import HERE, OUT, PANELS, panel, panel_case
from replay import log
from replay_updates import compare_inputs
from serial_channel import kernel
from stability import pair
from verify_workflow import RUN, prepare

from neuralngen.distributed import training as tr
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

EXTRA = (211, 353)
CACHE = OUT / "controller_seeds"


def fit(seed):
    source, _ = prepare()
    (reference, _), _ = panel("pilot", "decade")
    compare_inputs(source, reference)
    saved = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=True)
    curves = torch.cat([s["curves"] for s in saved["travel"]], dim=1)
    assert curves.shape == (3, 116, 336)
    torch.manual_seed(seed)
    region = RegionalStudy(source, device="cuda", response_recipe=recipe())
    assert region.signature == saved["fingerprint"]
    assert all(
        src["case"] == sig
        for src, sig in zip(saved["travel"], region.signatures, strict=True)
    )
    model = region.local
    model.network.dropout.p = DROPOUT
    task = Panel(region, curves)
    optimizer = torch.optim.Adam(model.parameters())
    history = []
    with tr._recurrent_precision(saved):
        for k in range(1, 15):
            stats = task.fit_pass(model, optimizer, k)
            assert stats["updates"] == 522 and stats["pass_count"] == k
            history.append({"seed": seed, **stats})
            if k in {1, 7, 10, 14}:
                log("controller", seed, k, stats["mean_loss"], stats["seconds"])
    CACHE.mkdir(parents=True, exist_ok=True)
    tr._save(
        CACHE / f"pass14_{seed}.pt", {k: v.cpu() for k, v in model.state_dict().items()}
    )
    pd.DataFrame(history).to_csv(
        HERE / f"controller_steps_{seed}.csv", index=False, float_format="%.15g"
    )


def one(job, panel_name="pilot"):
    seed, g = job
    fitted = g in PANELS[panel_name][0]
    study, _ = panel_case(PLAN_DATA["train"][g], g, "decade" if fitted else "short")
    net = study.domain.network
    area = np.asarray(net.area_km2)
    area = area / area.sum()
    screen = f"{panel_name}_decade_carried_{seed}_14"
    folder = OUT / screen
    path = f"pass14_{seed}.pt" if panel_name == "pilot" else f"confirm_{seed}.pt"
    model = restore(CACHE / path)
    updated = predict(study, model)
    with np.load(folder / f"external14/{g}.npz") as f:
        assert f["digest"] == restore(folder / "pass14.pt").digest().hex()
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        assert (
            f["split"] == study.validation.start
            and f["start"] == study.domain.times[0].isoformat()
        )
        original = f["local"]
        assert (
            original.shape == updated.shape
            and original.shape[1] == study.validation.stop
        )
    q, _ = solve(net, original, TRAINING_CFL_FACTOR, 0, ROOT / f"{screen}_14", g)
    p, _ = solve(net, updated, TRAINING_CFL_FACTOR, 0, CACHE / model.digest().hex(), g)
    records = []
    for key, cut in (
        {"fit": study.train, "future": study.validation}
        if fitted
        else {"probe": study.validation}
    ).items():
        row = {"gauge": g, "period": key, "seed": seed, "hours": cut.stop - cut.start}
        for arm, output in [("screen", q), ("workflow", p)]:
            stats = score(study.observed[0, cut].numpy(), output[cut])
            for metric in ("nse", "bias_pct", "passed"):
                row[f"{arm}_new_{metric}"] = stats[metric]
        row.update(
            pair(
                area,
                original[:, cut].astype(float),
                updated[:, cut].astype(float),
                q[cut],
                p[cut],
            )
        )
        records.append(row)
    log("controller", seed, g, len(records))
    return records


def evaluate(seed):
    kernel()
    known, probes = PANELS["pilot"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(
            chain.from_iterable(pool.map(one, [(seed, g) for g in known + probes]))
        )
    assert len(rows) == 20
    pd.DataFrame(rows).to_csv(
        HERE / f"controller_pair_{seed}.csv", index=False, float_format="%.12g"
    )


def summarize():
    def read(tag):
        return pd.read_csv(HERE / f"{tag}.csv", dtype={"gauge": str})

    data = pd.concat(
        [read("controller_effect").assign(seed=101)]
        + [read(f"controller_pair_{seed}") for seed in EXTRA],
        ignore_index=True,
        join="inner",
    )
    index = ["gauge", "period", "seed"]
    df = data.set_index(index).sort_index()
    ref = read("budget_pilot_gauges")
    ref = (
        ref[(ref["mode"] == "sv") & (ref.clock == "decade")]
        .set_index(index)
        .sort_index()
    )
    assert len(df) == 60 and df.index.is_unique
    pd.testing.assert_index_equal(df.index, ref.index)
    for col in ("nse", "bias_pct", "passed"):
        np.testing.assert_allclose(
            df[f"screen_new_{col}"], ref[col], rtol=1e-8, atol=1e-8
        )
    df["nse_gain"] = df.workflow_new_nse - df.screen_new_nse
    df["abs_bias_gain_pp"] = (
        df.screen_new_bias_pct.abs() - df.workflow_new_bias_pct.abs()
    )
    df.to_csv(HERE / "controller_seeds.csv", float_format="%.12g")
    groups = df.groupby(["seed", "period"]).agg(
        n=("hours", "size"),
        original=("screen_new_passed", "sum"),
        updated=("workflow_new_passed", "sum"),
        nse=("workflow_new_nse", "median"),
        nse_gain=("nse_gain", "median"),
        local_diff=("local_difference_pct", "median"),
        outlet_diff=("outlet_difference_pct", "median"),
    )
    print(groups.round(4).to_string())
    print(df.groupby("period").median().T.round(4).to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fit", type=int, choices=EXTRA)
    mode.add_argument("--evaluate", type=int, choices=EXTRA)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.fit:
        fit(args.fit)
    elif args.evaluate:
        evaluate(args.evaluate)
    else:
        summarize()
