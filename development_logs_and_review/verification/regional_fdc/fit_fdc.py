"""Isolated FDC experiment. Keep the deployed trainer and its artifacts untouched."""

import argparse
from pathlib import Path
from unittest.mock import patch

import owp_regional as regional
import pandas as pd
import torch
from panels import OUT, PANELS
from replay import log
from verify_workflow import RUN, prepare

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import loss_contribution
from neuralngen.training.loss import energy_distance

HERE = Path(__file__).resolve().parent
WORK = OUT.parents[1] / "regional_fdc"
SEEDS = (101, 211, 353)
ARMS = {"control": 0.0, "light": 0.1, "equal": 1.0}
PASSES = (7, 10, 14)


def fdc_by_station(p, y):
    """Half energy distance per row, with identical observed-hour support."""
    valid = y.isfinite()
    # Padding sorts after valid samples. Mask intervals to padding before
    # differencing so neither infinity nor an unobserved hour enters the sum.
    ranks = torch.cat([p, y], dim=1).masked_fill(~valid.repeat(1, 2), torch.inf)
    value, order = ranks.sort(1)
    n = valid.sum(1, keepdim=True)
    mass = torch.cat([valid, -valid.to(p.dtype)], dim=1) / n.clamp_min(1)
    gap = mass.gather(1, order).cumsum(1)[:, :-1]
    finite = value.isfinite()
    width = value.masked_fill(~finite, 0).diff(dim=1).masked_fill(~finite[:, 1:], 0)
    return (width.relu() * gap.square()).sum(1, keepdim=True)


def fdc_contribution(p, y, scale, counts):
    # One unit per gauge per pass. Normalize energy once (linear units).
    weight = y.isfinite().sum(1, keepdim=True) / counts.to(p)
    return (fdc_by_station(p, y) / scale * weight).mean()


def check(device):
    rng = torch.Generator().manual_seed(714)
    for n in (1, 167, 168):
        p = (
            torch.randn(8, n, dtype=torch.double, generator=rng)
            .to(device)
            .requires_grad_()
        )
        y = torch.randn(8, n, dtype=torch.double, generator=rng).to(device)
        y[1, 0::4] = torch.nan
        y[2, :] = torch.nan
        y[3, 1:] = torch.nan
        y[4, :] = 0
        y[5] = p[5].detach().flip(0)
        y[6] = p[6].detach()
        v = y.isfinite()
        scale = torch.linspace(0.05, 1.0, len(y), device=device, dtype=p.dtype)[:, None]
        counts = torch.arange(500, 508, device=device)[:, None]
        z = fdc_contribution(p, y, scale, counts)
        ref = sum(
            energy_distance(a[m], b[m]) * m.sum() / s / c
            for a, b, m, s, c in zip(p, y, v, scale[:, 0], counts[:, 0], strict=True)
            if m.any()
        ) / len(y)
        torch.testing.assert_close(z, ref, atol=1e-14, rtol=1e-12)
        (grad,) = torch.autograd.grad(z, p)
        (oracle,) = torch.autograd.grad(ref, p)
        torch.testing.assert_close(grad, oracle, atol=1e-14, rtol=1e-11)
        assert torch.equal(grad[~v], torch.zeros_like(grad[~v]))
        assert grad[5:7].count_nonzero() == 0
        assert fdc_by_station(p, y)[5:7].max() < 1e-20
    log("Reference value and derivative checks passed", device)


def fit(source, saved, curves, seed, arm):
    name = f"{arm}_{seed}"
    output = WORK / name
    output.mkdir(exist_ok=True, parents=True)
    if (output / "done").exists():
        log("already complete", name)
        return
    torch.manual_seed(seed)
    study = regional.RegionalStudy(
        source, device="cuda", response_recipe=regional.recipe()
    )
    assert study.signature == saved["fingerprint"]
    assert [t["case"] for t in saved["travel"]] == list(study.signatures)
    model = study.local
    model.network.dropout.p = regional.DROPOUT
    task = regional.Panel(study, curves)
    opt = torch.optim.Adam(model.parameters())
    strength = ARMS[arm]
    history = []

    def objective(q, y, scale, counts):
        residual = loss_contribution(q, y, scale, counts)
        return residual + strength * fdc_contribution(q, y, scale, counts)

    fn = objective if strength else loss_contribution
    with tr._recurrent_precision(saved), patch.object(
        regional, "loss_contribution", fn
    ):
        for k in range(1, PASSES[-1] + 1):
            stats = task.fit_pass(model, opt, k)
            assert stats["updates"] == 522 and stats["pass_count"] == k
            history.append(dict(**stats, arm=arm, seed=seed, coefficient=strength))
            if k in PASSES:
                tr._save(
                    output / f"pass{k}.pt",
                    {name: t.cpu() for name, t in model.state_dict().items()},
                )
            if k in (1, 4, 7, 10, 14):
                log(name, k, round(stats["mean_loss"], 6), round(stats["seconds"], 2))
    rng = torch.cuda.get_rng_state()
    if seed == 101:
        assert torch.equal(rng, saved["progress"]["cuda_rng"])
    if not strength:
        target = (
            saved["progress"]["model"]
            if seed == 101
            else torch.load(
                OUT / f"controller_seeds/pass14_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        for key, w in model.state_dict().items():
            assert torch.equal(w.cpu(), target[key]), key
        log("control exact", seed)
        tr._save(output / "rng.pt", rng)
    else:
        ref = torch.load(
            WORK / f"control_{seed}/rng.pt", map_location="cpu", weights_only=True
        )
        assert torch.equal(rng, ref)
    tr._write_csv(HERE / f"passes_{name}.csv", pd.DataFrame(history))
    (output / "done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    cli = parser.parse_args()
    torch.set_num_threads(1)
    check("cpu")
    if cli.check:
        raise SystemExit(0)
    source, _ = prepare()
    assert tuple(s.camels_source["gauge_id"] for s in source) == tuple(
        PANELS["pilot"][0]
    )
    check("cuda")
    saved = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=True)
    curves = torch.cat([d["curves"] for d in saved["travel"]], dim=1)
    assert curves.shape == (3, 116, 336)
    for seed in SEEDS:
        for arm in ARMS:
            fit(source, saved, curves, seed, arm)
