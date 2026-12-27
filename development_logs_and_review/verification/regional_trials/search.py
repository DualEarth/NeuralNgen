"""Development-only ablations. No workflow entry point can select these switches."""

import argparse
import json
import math
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from time import monotonic

import numpy as np
import pandas as pd
import torch
from panels import OUT, Arrays, panel
from replay import log
from response_fit import _initial_states

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import new_regional_model
from neuralngen.distributed.optimization import loss_contribution
from neuralngen.distributed.travel import TravelProjection


@dataclass(frozen=True)
class Trial:
    state: str = "carry"
    objective: str = "normalized"
    timing: str = "layers"
    jitter: float = 0.0
    chrono: bool = False
    offset: float = 0.05
    rate: float = 0.002
    drop: float = 0.1
    head: str = "clamp"
    prior: int = 336
    clip: float = 1.0
    burn: int = 0
    average: float = 0.0
    weight_decay: float = 0.0
    taper: bool = False


TRIALS = {
    "carried": Trial(),
    "cached": Trial(state="cache"),
    "pooled": Trial(objective="pooled"),
    "signed": Trial(head="signed"),
    "soft": Trial(head="anneal"),
    "slow": Trial(chrono=True),
    "smooth": Trial(objective="asinh"),
    "augmented": Trial(jitter=0.05),
    "offset": Trial(offset=0.01),
    "identity": Trial(timing="identity"),
    "rotated": Trial(state="rotate"),
    "weekly": Trial(objective="weekly"),
    "averaged": Trial(average=0.005),
    "deterministic": Trial(drop=0.0),
    "taper": Trial(taper=True),
    "light": Trial(drop=0.02),
    "month": Trial(prior=672),
    "rain": Trial(),
    "area": Trial(),
    "balance": Trial(offset=0.01, objective="volume"),
    "lumped": Trial(timing="lumped"),
}


def lump(data):
    """One area-mean terrain vector and one rainfall-runoff model per gauge."""
    out = copy(data)
    out.attributes = data.area @ data.attributes
    n = len(out.gauges)
    out.area = torch.eye(n, dtype=torch.double, device=data.area.device)
    out.index = torch.arange(n, device=data.area.device)
    out.taps = data.taps.new_ones((3, n, 1))
    return out


def initialize(data, recipe, device):
    model = new_regional_model(data.studies).to(device)
    model.network.dropout.p = recipe.drop
    if recipe.timing == "lumped":
        # The lumped control fits its moments to one row per gauge.
        with torch.no_grad():
            weather = data.weather[:, data.train]
            model.input_mean[:2] = weather.mean((0, 1))
            model.input_std[:2] = weather.std((0, 1), unbiased=False)
            model.input_mean[2:] = data.attributes.mean(0)
            model.input_std[2:] = data.attributes.std(0, unbiased=False)
            constant = model.input_std == 0
            model.input_std[constant] = 1
            model.network.lstm.weight_ih_l0[:, constant] = 0
    if recipe.chrono:
        # Balance the input and forget biases for half the cells, including
        # stores with nominal decay times of a month, season and year.
        with torch.no_grad():
            lstm = model.network.lstm
            h = model.hidden_size
            first = h // 2
            tau = torch.logspace(
                math.log10(24.0), math.log10(13140.0), h - first, device=device
            )
            b = (tau - 1).log()
            lstm.bias_ih_l0[first:h].zero_()
            lstm.bias_hh_l0[first:h].copy_(-b)
            lstm.bias_hh_l0[h + first : 2 * h].copy_(b)
    return model


def projection(data, kind):
    if kind in ("identity", "lumped"):
        return lambda x, n: data.area @ x[:, -n:].double()
    taps = data.taps
    if kind == "steady":
        taps = taps[1:2].expand(3, -1, -1)
    elif kind != "layers":
        raise ValueError(kind)
    return TravelProjection(data.area, taps, 168)


def batches(data, recipe, model):
    p = data.train
    windows = tr._training_windows(p)
    obs = data.observed[:, p]
    counts = obs.isfinite().sum(1, keepdim=True)
    if not counts.all():
        raise ValueError("No training labels for one of the source stations")
    device = data.area.device
    scale = (
        torch.stack([y[y.isfinite()].std(unbiased=False) for y in obs])[:, None].to(
            device
        )
        + recipe.offset
    )
    if recipe.objective == "volume":
        # One global training depth scale per gauge, estimated from valid labels.
        scale = (
            scale,
            torch.nanmean(obs, dim=1, keepdim=True).to(device).clamp_min(0.002),
        )
    if recipe.objective == "pooled":
        scale = model.output_std
    rows = []
    for w in windows:
        y = obs[:, w.start - p.start : w.stop - p.start]
        rows.append((w, y.to(device) if y.isfinite().any() else None))
    return rows, counts.to(device), scale


@torch.no_grad()
def draw(data, recipe, model):
    weather = data.weather[:, : data.train.stop]
    attrs = data.attributes
    if recipe.jitter:
        # Keep terrain constant within each time history. Each pass uses its
        # own perturbation. Inputs are unperturbed at every evaluation.
        attrs = (
            attrs + torch.randn_like(attrs) * model.input_std[2:] * recipe.jitter
        ).clamp_min(0)
    return weather.index_select(0, data.index), attrs


def advance(model, x, a, state, w, recipe):
    n = w.stop - w.start
    prefix = w.start - recipe.prior
    # Carry the boundary exactly one stride forward. Differentiating both
    # segments together credits the full 336 h of preceding exposure.
    if recipe.state in ("carry", "rotate"):
        q, state = model.signed_runoff(x[:, prefix : prefix + n], a, state)
        y, _ = model.signed_runoff(x[:, prefix + n : w.stop], a, state)
        return torch.cat([q, y], 1), tuple(t.detach() for t in state)
    if recipe.state == "cache":
        return model.signed_runoff(x[:, prefix : w.stop], a, state)
    raise ValueError(recipe.state)


def one_pass(
    data, recipe, model, operator, batch, optim, rng, average=None, softness=0.0
):
    start = monotonic()
    weather, attrs = draw(data, recipe, model)
    rows, counts, scale = batch
    plan = [slice(w.start - recipe.prior, w.stop - recipe.prior) for w, y in rows]
    if plan[0].start < 0:
        raise ValueError("Need a longer warm-up")
    if recipe.state == "cache":
        states = _initial_states(model, weather, attrs, plan)
        order = torch.randperm(len(rows), generator=rng).tolist()
    else:
        offset = (
            int(torch.randint(len(rows), (1,), generator=rng))
            if recipe.state == "rotate"
            else 0
        )
        state = _initial_states(model, weather, attrs, [plan[offset]])[0]
        order = list(range(offset, len(rows))) + list(range(offset))
    model.train()
    losses, norms = [], []
    for i in order:
        w, y = rows[i]
        if recipe.state == "cache":
            state = states[i]
        elif i == 0 and offset:
            # At the one wrap, recompute from the real warm-up. No information
            # from the end of the year can leak backwards in the recurrent state.
            state = _initial_states(model, weather, attrs, plan[:1])[0]
            model.train()
        with torch.set_grad_enabled(y is not None):
            optim.zero_grad(set_to_none=True)
            raw, state = advance(model, weather, attrs, state, w, recipe)
            if y is None:
                continue
            if recipe.head == "signed":
                x = raw
            elif recipe.head == "anneal" and softness > 0.0:
                x = torch.nn.functional.softplus(raw / softness) * softness
            elif recipe.head in ("clamp", "anneal"):
                x = raw.clamp_min(0.0)
            else:
                raise ValueError(recipe.head)
            q = operator(x, w.stop - w.start)
            if recipe.objective == "volume":
                hourly, typical = scale
                loss = len(rows) * loss_contribution(q, y, hourly, counts)
                valid = y.isfinite()
                n = valid.sum(1, keepdim=True)
                denominator = typical * n.clamp_min(1)
                total = torch.asinh(
                    q.masked_fill(~valid, 0.0).sum(1, keepdim=True) / denominator
                )
                ref = torch.asinh(
                    y.masked_fill(~valid, 0.0).sum(1, keepdim=True) / denominator
                )
                loss = (
                    loss
                    + 0.25 * len(rows) * ((total - ref).square() * n / counts).mean()
                )
            elif recipe.objective == "asinh":
                q = torch.asinh(q / scale)
                y = torch.asinh(y / scale)
                loss = len(rows) * loss_contribution(q, y, 1.0, counts)
            else:
                loss = len(rows) * loss_contribution(q, y, scale, counts)
                if recipe.objective == "weekly":
                    e = (q - y).masked_fill(~y.isfinite(), 0.0) / scale
                    n = y.isfinite().sum(1, keepdim=True).clamp_min(1)
                    weekly = (
                        len(rows)
                        * (e.sum(1, keepdim=True).square() / (n * counts)).mean()
                    )
                    loss = (weekly + loss) / 2
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.clip, error_if_nonfinite=True
            )
            optim.step()
            if average is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(average.parameters()),
                        list(model.parameters()),
                        recipe.average,
                    )
            norms.append(norm)
            losses.append(loss.detach())
    norms = torch.stack(norms)
    loss = float(torch.stack(losses).sum() / len(rows))
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    return {
        "loss": loss,
        "updates": len(norms),
        "clipped": int((norms > recipe.clip).sum()),
        "zero": int((norms == 0).sum()),
        "seconds": monotonic() - start,
    }


@torch.no_grad()
def rollout(data, model):
    # One uninterrupted forecast with no jitter or dropout. The hydraulic
    # approximation is used for screening only. Terminal tests use Saint-Venant.
    model.eval()
    state = None
    output = []
    at_boundary = None
    for a, b in ((0, data.train.stop), (data.validation.start, data.validation.stop)):
        for i in range(a, b, 504):
            weather = data.weather[:, i : min(i + 504, b)].index_select(0, data.index)
            x, state = model(weather, data.attributes, state)
            output.append(x)
        if a == 0:
            at_boundary = state
    return torch.cat(output, 1), at_boundary


def summary(g, y, q, volume, ratio, area, dry):
    valid = np.isfinite(y)
    ref, pred = y[valid], q[valid]
    nse = (
        1 - np.mean((pred - ref) ** 2) / np.var(ref)
        if len(ref) and ref.std() > 0
        else np.nan
    )
    bias = 100 * (pred.sum() / ref.sum() - 1) if ref.sum() > 0 else np.nan
    return {
        "gauge": g,
        "valid": int(valid.sum()),
        "nse": nse,
        "bias": bias,
        "passed": bool(nse >= 0.5 and abs(bias) <= 25),
        "inactive": int((volume == 0).sum()),
        "divides": len(ratio),
        "max_ratio": np.max(ratio),
        "area_gt_rain": float(area @ (ratio > 1.0)),
        "max_dry": np.max(dry),
        "dry_gt_01": int((dry > 0.1).sum()),
    }


@torch.no_grad()
def screen(data, model, probes=False):
    local, state = rollout(data, model)
    dry = torch.empty((len(local), 168, 2), device=local.device, dtype=torch.double)
    dry[:, :, 0] = 0.0
    dry[:, :, 1] = 288.0
    for _ in range(13):
        out, state = model(dry, data.attributes, state)
    stress = out.double().mean(1).cpu().numpy()
    # Keep only fully initialized hours of each overlap-save convolution.
    # 2353 + 335 would be a valid size too. 1713 + 335 is a power of two.
    width = 2048 - data.taps.shape[2] + 1
    operator = TravelProjection(data.area, data.taps, width)
    p = data.train if not probes else data.validation
    pred = torch.zeros_like(data.observed, device=local.device)
    for i in range(p.start, data.end, width):
        n = min(width, data.end - i)
        pred[:, i : i + n] = operator(local[:, i + 1 - data.taps.shape[-1] : i + n], n)
    rows = []
    periods = (
        {"probe": data.validation}
        if probes
        else {"fit": data.train, "future": data.validation}
    )
    for role, cut in periods.items():
        volume = local[:, cut].double().sum(1).cpu().numpy()
        rain = data.weather[:, cut, 0].sum(1).cpu().numpy()
        weights = data.area.cpu().numpy()
        q = pred[:, cut].cpu().numpy()
        y = data.observed[:, cut].numpy()
        for i, g in enumerate(data.gauges):
            mask = weights[i] > 0
            props = summary(
                g,
                y[i],
                q[i],
                volume[mask],
                volume[mask] / rain[i],
                weights[i, mask],
                stress[mask],
            )
            rows.append({"period": role, **props})
    return rows


def recap(rows):
    df = pd.DataFrame(rows)
    return {
        period: {
            "passes": int(d.passed.sum()),
            "nse": round(d.nse.median(), 4),
            "bias": round(d.bias.abs().median(), 1),
            "dry": round(d.max_dry.max(), 4),
            "max_ratio": round(d.max_ratio.max(), 3),
            "dead": int(d.inactive.sum()),
        }
        for period, d in df.groupby("period")
    }


def run(a, b, opts, trial):
    t0 = monotonic()
    device = a.area.device
    torch.manual_seed(opts.seed)
    rng = torch.Generator().manual_seed(opts.seed + 701)
    milestones = opts.at
    r = TRIALS[trial]
    if r.timing == "lumped":
        a, b = lump(a), lump(b)
    name = f"{opts.panel}_{opts.clock}_{trial}_{opts.seed}_{milestones[-1]}"
    config = {
        "panel": opts.panel,
        "clock": opts.clock,
        "at": milestones,
        "source": a.gauges,
        "probe": b.gauges,
        "recipe": asdict(r),
        "seed": opts.seed,
        "device": str(device),
    }
    if trial == "area":
        config["moments"] = "equal_basin_weight_by_incremental_area"
    if trial == "rain":
        config["training_rain"] = "paired_AORC_NLDAS"
    if not r.average:
        config["recipe"].pop("average")
    if not r.taper:
        config["recipe"].pop("taper")
    folder = OUT / name
    if (folder / "done").exists():
        assert json.loads((folder / "config.json").read_text()) == config
        log("reuse", name)
        return
    folder.mkdir(exist_ok=True, parents=True)
    tr._write_json(folder / "config.json", config)
    paired = None
    if trial == "rain":
        from paired_rain import PairedRain

        paired = PairedRain(a, opts.seed, milestones[-1])
        tr._write_csv(folder / "rain.csv", paired.summary)
    model = initialize(a, r, device)
    if trial == "area":
        from moments import moments

        # The normalization changes only the four input coordinates.
        # Retain the same raw labels, output scale and optimizer trajectory
        # initialization, including the masking and dropout random stream.
        mu, sd = moments(a.studies)
        assert torch.isfinite(mu).all() and torch.isfinite(sd).all() and (sd > 0).all()
        model.input_mean.copy_(mu)
        model.input_std.copy_(sd)
    average = deepcopy(model).requires_grad_(False) if r.average else None
    operator = projection(a, r.timing)
    batch = batches(a, r, model)
    if r.weight_decay:
        optim = torch.optim.AdamW(model.parameters(), weight_decay=r.weight_decay)
    else:
        optim = torch.optim.Adam(model.parameters())
    log("begin", name, len(a.index), "divides", len(batch[0]), "windows")
    rows, history = [], []
    for current in range(1, milestones[-1] + 1):
        rate = r.rate * (
            0.05 + 0.95 * (1 + math.cos(math.pi * (current - 1) / milestones[-1])) / 2
        )
        for group in optim.param_groups:
            group["lr"] = rate
        if r.taper:
            # Turn down regularization over the middle third of fitting.
            scale = 2 - 3 * (current - 1) / milestones[-1]
            model.network.dropout.p = r.drop * max(0.0, min(1.0, scale))
        softness = 0.02 * max(0.0, 1.0 - 2 * (current - 1) / milestones[-1])
        training = paired.training(current) if paired else a
        stats = one_pass(
            training, r, model, operator, batch, optim, rng, average, softness
        )
        history.append({"pass_count": current, "rate": rate, **stats})
        tr._write_csv(folder / "passes.csv", pd.DataFrame(history))
        if current in milestones:
            candidate = model if average is None else average
            tr._save(
                folder / f"pass{current}.pt",
                {k: v.cpu() for k, v in candidate.state_dict().items()},
            )
            scores = screen(a, candidate)
            scores += screen(b, candidate, True)
            rows.extend([{"pass_count": current, **s} for s in scores])
            tr._write_csv(folder / "screen.csv", pd.DataFrame(rows))
            log(name, current, round(monotonic() - t0, 1), "s", recap(scores))
        elif current % 4 == 0 or current == 1:
            log(
                name,
                current,
                "loss",
                round(stats["loss"], 4),
                round(stats["seconds"], 2),
                "s",
            )
    (folder / "done").touch()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+", choices=tuple(TRIALS))
    p.add_argument("--panel", choices=("pilot", "confirm"), default="pilot")
    p.add_argument(
        "--clock", choices=("year", "short", "spin", "decade"), default="short"
    )
    p.add_argument("--at", type=int, nargs="+", default=[12, 25, 38, 51])
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cuda:0")
    opts = p.parse_args()
    torch.set_num_threads(1)
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        a, b = (Arrays(s, k, opts.device) for s, k in panel(opts.panel, opts.clock))
        for name in opts.trials:
            run(a, b, opts, name)


if __name__ == "__main__":
    main()
