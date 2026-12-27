"""CPU controls on initial head weights and first-pass clipping sensitivity."""

import argparse
import math
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from gate_audit import (
    HERE,
    PRIOR,
    WIDTH,
    Gauge,
    checkpoint,
    overlap,
    pack,
    restore,
    save,
    setup,
)
from owp_regional import OFFSET, Panel

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import loss_contribution


@torch.no_grad()
def frozen(model, panel, studies):
    model.eval()
    state = None
    x = torch.cat([s.domain.forcing[:, : s.validation.stop] for s in studies])
    result = []
    for cut in tr._chunks(0, studies[0].validation.stop):
        q, state = model(x[:, cut], panel.attributes, state)
        result.append(q)
    z = torch.cat(result, dim=1)
    output = []
    for role, period in (("fit", studies[0].train), ("future", studies[0].validation)):
        merged = []
        for cut in tr._chunks(period.start, period.stop):
            merged.append(
                panel.router(z[:, cut.start - PRIOR : cut.stop], cut.stop - cut.start)
            )
        full = torch.cat(merged, 1)
        for i, s in enumerate(studies):
            y = s.observed_depth()[0, period]
            valid = y.isfinite()
            obs = y[valid]
            pred = full[i, valid]
            mse = float((pred - obs).square().mean())
            nse = 1 - mse / float(obs.var(unbiased=False))
            bias = 100 * float(pred.sum() / obs.sum() - 1)
            output.append(
                {
                    "gauge": s.camels_source["gauge_id"],
                    "period": role,
                    "nse": nse,
                    "bias": bias,
                    "passed": int(nse >= 0.5 and abs(bias) <= 25),
                    "loss": mse / float(panel.scale[i].item()) ** 2,
                }
            )
    return output


def token():
    generator = torch.Generator()
    generator.set_state(torch.get_rng_state())
    return int(torch.randint(0, 2**61, (), generator=generator))


def fit_pass(model, panel, optimizer, gauges, epoch, start, path, prior, cap=1.0):
    rate = 0.002 * (0.05 + 0.95 * (1 + math.cos(math.pi * (epoch - 1) / 14)) / 2)
    for group in optimizer.param_groups:
        group["lr"] = rate
    if prior is None:
        h = panel.initial_state(model)
        items = []
    else:
        for g, values in zip(gauges, prior["gauges"]):
            restore(g, values)
        h = prior["state"]
        items = prior["items"]
        torch.set_rng_state(prior["rng"])
    model.train()
    # Match the historical CPU replay while production expands only active windows.
    weather = panel.forcing(slice(None))
    for week, (cut, y) in enumerate(zip(panel.windows, panel.labels), 1):
        if week <= len(items):
            continue
        assert y is not None
        optimizer.zero_grad(set_to_none=True)
        features = []
        hook = model.network.head.register_forward_pre_hook(
            lambda _, args, features=features: features.append(args[0].detach())
        )
        try:
            raw, h = overlap(model, weather, panel.attributes, cut, h)
        finally:
            hook.remove()
        x = raw.clamp_min(0)
        x.retain_grad()
        raw.retain_grad()
        q = panel.router(x, cut.stop - cut.start)
        loss = len(panel.windows) * loss_contribution(q, y, panel.scale, panel.counts)
        loss.backward()
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cap, error_if_nonfinite=True
            )
        )
        optimizer.step()
        offset = 0
        heads = []
        pre = 0.0
        zero = 0
        for j, g in enumerate(gauges):
            rows = slice(offset, offset + len(g.divides))
            offset = rows.stop
            if y[j].isfinite().any():
                g.metrics(
                    week,
                    0,
                    raw[rows],
                    x[rows],
                    q[j],
                    x.grad[rows],
                    raw.grad[rows],
                    model.output_std,
                    head_inputs=[t[rows] for t in features],
                )
                info = g.weekly[-1]
                heads.append(info["head_bias"])
                pre += info["loss"]
                zero += info["zero"]
        assert offset == len(raw)
        np.testing.assert_allclose(pre, float(loss.detach()), rtol=1e-11, atol=1e-12)
        unscaled = float(model.network.head.bias.grad.item()) * max(
            1.0, (norm + 1e-6) / cap
        )
        assert abs(unscaled - sum(heads)) < 2e-5 * sum(abs(a) for a in heads) + 1e-6
        items.append(
            {
                "week": week,
                "rate": rate,
                "loss": pre,
                "grad_norm": norm,
                "zero": zero,
                "rng": token(),
            }
        )
        if week % 52 == 0 or week in (1, 522):
            checkpoint(
                path,
                {
                    "epoch": epoch,
                    "state": h,
                    "rng": torch.get_rng_state(),
                    "items": items,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "gauges": [pack(g) for g in gauges],
                },
            )
        if week in (1, 2, 13, 26, 52, 104, 156, 208, 260, 312, 364, 416, 468, 522):
            print(
                epoch,
                week,
                round(pre, 5),
                zero,
                round(monotonic() - start, 1),
                flush=True,
            )
    return pd.DataFrame(items)


def run(mode, seed, passes, resume):
    start = monotonic()
    pairs, m = setup(seed)
    studies = tuple(s for s, _ in pairs)
    r = SimpleNamespace(studies=studies, first=studies[0], device=torch.device("cpu"))
    panel = Panel(r, torch.cat([k for _, k in pairs], dim=1))
    assert len(panel.windows) == 522 and WIDTH == tr.CHUNK_HOURS and OFFSET == 0.05
    assert len(panel.attributes) == 116
    m.network.dropout.p = 0.1
    if mode == "mean":
        with torch.no_grad():
            m.network.head.weight.zero_()
            m.network.head.bias.zero_()
    opt = torch.optim.Adam(m.parameters())
    path = HERE / f".{mode}_{seed}.pt"
    prior = None
    first = 1
    if resume:
        prior = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        first = prior["epoch"]
        assert first <= passes
    print(mode, seed, flush=True)
    for epoch in range(first, passes + 1):
        gs = [Gauge(s, t) for s, t in pairs]
        history = fit_pass(
            m,
            panel,
            opt,
            gs,
            epoch,
            start,
            path,
            prior,
            cap=5.0 if mode == "cap5" else 1.0,
        )
        prior = None
        info = {"path": mode, "seed": seed, "pass_count": epoch}
        name = f"{mode}_{seed}_{epoch}"
        history.assign(**info).to_csv(
            HERE / f"{name}_steps.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
        save(name, gs, info)
        data = pd.DataFrame(frozen(m, panel, studies)).assign(**info)
        data.to_csv(HERE / f"{name}_scores.csv", index=False, float_format="%.12g")
        print(
            data.groupby("period").agg(
                median=("nse", "median"),
                passed=("passed", "sum"),
                loss=("loss", "mean"),
            ),
            round(monotonic() - start, 1),
            flush=True,
        )

    path.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["base", "mean", "cap5"])
    p.add_argument("seed", type=int, choices=[101, 902, 2026])
    p.add_argument("--passes", type=int, choices=[1, 2], default=2)
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(1)
    run(opts.mode, opts.seed, 1 if opts.mode == "cap5" else opts.passes, opts.resume)


if __name__ == "__main__":
    main()
