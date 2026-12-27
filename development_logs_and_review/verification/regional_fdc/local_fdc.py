"""Fit on synthetic outlet gauges, then check the hidden local runoff field."""

import argparse
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import recovery
import search
import torch
from anomaly import metrics, predict
from fit_fdc import ARMS, HERE, WORK, fdc_contribution, loss_contribution
from independent import restore
from replay import log
from replay_fdc import energy
from teacher import Scenario

from neuralngen.distributed import training as tr

TEACHER = Scenario(spatial=True)
PASSES = 100


def folder(seed, arm):
    return WORK / f"spatial_{arm}_{seed}"


def train(studies, taps, seed):
    masked = []
    for s in studies:
        y = s.observed.clone()
        y[:, s.validation] = torch.nan
        assert y.isfinite().sum() == 8736
        masked.append(replace(s, observed=y))

    for arm, strength in ARMS.items():
        out = folder(seed, arm)
        if (out / "done").exists():
            continue
        out.mkdir(exist_ok=True, parents=True)
        case = SimpleNamespace(arrays=TEACHER.arrays, cache=out)

        def combined(q, y, scale, counts, coefficient=strength):
            return loss_contribution(
                q, y, scale, counts
            ) + coefficient * fdc_contribution(q, y, scale, counts)

        objective = combined if strength else loss_contribution
        log("outlet-only spatial fit", arm, seed)
        with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}), patch.object(
            search, "loss_contribution", objective
        ):
            recovery.fit(tuple(masked), taps, seed, "layers", "cuda:0", PASSES, case)
        name = f"layers_{seed}_"
        if seed == 101 and arm == "control":
            for k in (1, 25, 50, PASSES):
                path = f"{name}{k}.pt"
                sd = torch.load(out / path, weights_only=True, map_location="cpu")
                baseline = torch.load(
                    TEACHER.cache / path, weights_only=True, map_location="cpu"
                )
                assert sd.keys() == baseline.keys()
                assert all(torch.equal(t, baseline[key]) for key, t in sd.items())
            log("All four synthetic controls match")
        hist = pd.read_csv(out / f"{name}passes.csv")
        assert (
            len(hist) == PASSES
            and (hist.updates == 52).all()
            and (hist.zero == 0).all()
        )
        rng = torch.cuda.get_rng_state()
        if arm == "control":
            tr._save(out / "rng.pt", rng)
        else:
            assert torch.equal(
                rng, torch.load(folder(seed, "control") / "rng.pt", weights_only=True)
            )
        (out / "done").touch()


def evaluate(studies, seed):
    results, local = [], []
    for arm in ARMS:
        directory = folder(seed, arm)
        assert (directory / "done").is_file()
        model = restore(directory / f"layers_{seed}_{PASSES}.pt")
        for s in studies:
            g = s.camels_source["gauge_id"]
            net = s.domain.network
            area = np.asarray(net.area_km2)
            w = area / area.sum()
            with np.load(TEACHER.cache / f"{g}_teacher.npz") as f:
                np.testing.assert_array_equal(f["divide"], net.divide_ids)
                y = f["q"]
            x = predict(s, model)
            for period, cut in [("fit", s.train), ("future", s.validation)]:
                row = {"arm": arm, "seed": seed, "gauge": g, "period": period}
                m, nse, bias, _, _ = metrics(y[:, cut], x[:, cut], w)
                results.append({**row, **m})
                for i, name in enumerate(net.divide_ids):
                    obs, sim = y[i, cut], x[i, cut]
                    local.append(
                        dict(
                            **row,
                            divide=name,
                            nse=nse[i],
                            bias_pct=bias[i],
                            fdc_std=energy(sim, obs) / (obs.std() + 0.05),
                            passed=int(nse[i] >= 0.5 and abs(bias[i]) <= 25),
                        )
                    )
    df = pd.DataFrame(local)
    assert len(df) == len(ARMS) * 116 * 2
    if seed == 101:
        ref = pd.read_csv(TEACHER.cache / "layers_101_100_evaluation.csv")
        ref = ref[ref.level == "divide"]
        left = df[df.arm == "control"].merge(
            ref,
            left_on=["divide", "period"],
            right_on=["location", "period"],
            validate="one_to_one",
        )
        assert len(left) == 232
        np.testing.assert_allclose(left.nse_x, left.nse_y, atol=1e-4, rtol=1e-4)
    grouped = df.assign(abs_bias_pct=df.bias_pct.abs()).groupby(["period", "arm"])
    log(
        "divide medians",
        grouped[["nse", "abs_bias_pct", "fdc_std"]]
        .median()
        .join(grouped.passed.sum())
        .round(5)
        .to_string(),
    )
    out = pd.DataFrame(results)
    log(
        "spatial skill",
        out.groupby(["period", "arm"]).anomaly_skill.median().round(5).to_string(),
    )
    df.to_csv(HERE / f"local_divides_{seed}.csv", index=False, float_format="%.10g")
    out.to_csv(HERE / f"local_networks_{seed}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    data, taps = recovery.prepare(TEACHER)
    if args.check:
        assert sum(len(s.domain.network) for s in data) == 116
        assert taps.shape == (3, 116, 336)
        assert all(s.observed[0, s.train].isfinite().sum() == 8736 for s in data)
        log("spatial inputs ready")
    else:
        train(data, taps, args.seed)
        evaluate(data, args.seed)
