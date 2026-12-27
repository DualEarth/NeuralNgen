"""Resource and gradient preflight on the first few real source weeks.

No optimizer step is taken, no checkpoint of fitted weights is saved and no
formal spatial evaluation is run. CUDA uses fresh stationary response solves.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import pandas as pd
import torch
from approximation import read
from owp_archive import load_archive
from owp_regional import Panel, RegionalStudy, recipe
from panels import HERE, OUT
from replay import PLAN, log

from neuralngen.distributed import training as tr
from neuralngen.distributed import travel
from neuralngen.distributed.optimization import loss_contribution


def prepare():
    cfg = json.loads(PLAN.read_text())
    assert len(cfg["train"]) == 41 and not set(cfg["train"]) & set(cfg["holdout"])
    with ProcessPoolExecutor(max_workers=6) as pool:
        studies = list(pool.map(load_archive, cfg["train"].values()))
    for g, s in zip(cfg["train"], studies):
        assert s.camels_source["gauge_id"] == g
        assert s.domain.times[s.validation.stop] == pd.Timestamp("2012-10-01")
        s.observed[:, s.test] = torch.nan
    return studies


def compile_panel(region, device):
    kernels = []
    audit = []
    for i, (s, system) in enumerate(zip(region.studies, region.systems)):
        now = monotonic()
        g = s.camels_source["gauge_id"]
        cached = torch.from_numpy(read(g, s.domain.network.divide_ids))
        if device == "cuda":
            file = OUT / "setup" / f"{g}.pt"
            file.parent.mkdir(parents=True, exist_ok=True)
            if not file.is_file():
                curves, rows = travel.calibrate(s, system.channel)
                tr._save(
                    file,
                    {
                        "curves": curves,
                        "rows": rows,
                        "case": region.signatures[i],
                        "factor": system.channel.proposal_factor,
                    },
                )
            entry = torch.load(file, map_location="cpu", weights_only=True)
            assert entry["case"] == region.signatures[i]
            assert entry["factor"] == system.channel.proposal_factor
            curves = entry["curves"]
            discrepancy = (curves - cached).abs().sum(-1)
            for row, delta in zip(entry["rows"], discrepancy):
                audit.append({"gauge": g, **row, "max_L1_change": float(delta.max())})
            log(
                "profile",
                i + 1,
                g,
                round(monotonic() - now, 1),
                "s",
                "L1",
                round(float(discrepancy.max()), 6),
            )
        else:
            curves = cached
        kernels.append(curves)
    if audit:
        tr._write_csv(HERE / "calibration.csv", pd.DataFrame(audit))
    return Panel(region, torch.cat(kernels, 1))


def check(region, panel, device):
    model = region.local
    start = monotonic()
    local = []
    for s in region.studies:
        local.extend(
            (s.camels_source["gauge_id"], divide)
            for divide in s.domain.network.divide_ids
        )
    table = pd.DataFrame(local, columns=["gauge", "divide"])
    size = len(table)
    count = torch.zeros((size, 3), device=region.device, dtype=torch.long)
    # Keep a view of the rates at which the overlap-save operator is evaluated.
    project = panel.router
    history = []

    def collect(x, n):
        x.retain_grad()
        history.append(x)
        return project(x, n)

    panel.router = collect
    state = panel.initial_state(model)
    model.train()
    log("spin seconds", round(monotonic() - start, 2))
    stages = []
    for k in range(4):
        now = monotonic()
        model.zero_grad(set_to_none=True)
        y = panel.labels[k]
        q, state = panel.advance(model, panel.windows[k], state)
        loss = len(panel.windows) * loss_contribution(q, y, panel.scale, panel.counts)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        x = history.pop()
        assert torch.isfinite(q).all() and torch.isfinite(loss) and norm > 0
        assert torch.isfinite(x.grad).all()
        assert not any(v.requires_grad for v in state)
        a = x.detach() > 0
        # Suppress FFT roundoff in the discarded prefix. This is a signal
        # availability test relative to each divide's own weekly maximum.
        signal = x.grad.abs()
        b = signal > 1e-8 * signal.amax(1, keepdim=True)
        count += torch.stack([b.sum(1), a.sum(1), (a & b).sum(1)], dim=1)
        info = {
            "device": device,
            "weather_rows": len(panel.weather),
            "weather_mb": panel.weather.nbytes / 1e6,
            "week": k + 1,
            "loss": float(loss.detach()),
            "grad_norm": float(norm),
            "labels": int(y.isfinite().sum()),
            "active_gauges": int(y.isfinite().any(1).sum()),
            "rate_signal": int(b.any(1).sum()),
            "through_active_head": int((a & b).any(1).sum()),
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1e6
            if device == "cuda"
            else None,
            "seconds": monotonic() - now,
        }
        stages.append(info)
        log(info)
        del x, q, loss
    for j, k in enumerate(["rate_hours", "active_hours", "shared_hours"]):
        table[k] = count[:, j].cpu().numpy()
    assert size == 2348 and table["divide"].is_unique
    assert len(region.studies) == 41 and len(panel.windows) == 522
    log(
        "effective across four overlapping contexts",
        int((table.shared_hours > 0).sum()),
    )
    tr._write_csv(HERE / f"preflight_{device}.csv", pd.DataFrame(stages))
    tr._write_csv(HERE / f"preflight_{device}_divides.csv", table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = prepare()
    if args.device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(tr.SEED)
    region = RegionalStudy(data, device=args.device, response_recipe=recipe())
    region.local.network.dropout.p = recipe()["dropout"]
    region.prepare_routing(required=str(region.device))
    log("setup", region.signature)
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        panel = compile_panel(region, args.device)
        check(region, panel, args.device)


if __name__ == "__main__":
    main()
