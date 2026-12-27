"""CPU audit of gauge and divide credit at the archived regional pilot weights."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from panels import OUT, PANELS, PLAN, panel_case

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import new_regional_model
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.travel import HORIZON, RATES, TravelProjection

HERE = Path(__file__).resolve().parent / "credit"
RUN = OUT / "pilot_decade_carried_101_14"
WIDTH = 168
PRIOR = 336
GAIN = 1.0e-8
TINY = 1.0e-12
DROP_SAMPLES = 2


def setup(seed=101):
    plan = json.loads(PLAN.read_text())
    record = json.loads((RUN / "config.json").read_text())
    ids = tuple(record["source"])
    assert ids == PANELS["pilot"][0] and set(ids) <= plan["train"].keys()
    assert not set(ids) & set(plan["holdout"])
    assert record["recipe"]["prior"] == PRIOR == HORIZON
    assert record["recipe"]["drop"] == 0.1 and record["recipe"]["offset"] == 0.05
    assert record["at"] == [3, 7, 10, 14]
    pairs = [panel_case(plan["train"][g], g, "decade") for g in ids]
    torch.random.default_generator.manual_seed(seed)
    studies = tuple(t for t, _ in pairs)
    model = new_regional_model(studies)
    return pairs, model


@torch.no_grad()
def warm(model, study, start):
    model.eval()
    state = None
    x = study.domain.forcing
    for cut in tr._chunks(0, start):
        _, state = model(x[:, cut], study.domain.attributes, state)
    return state


def overlap(model, x, a, cut, state):
    left, right = cut.start - PRIOR, cut.stop - PRIOR
    pre, boundary = model.signed_runoff(x[:, left:right], a, state)
    seq, _ = model.signed_runoff(x[:, right : cut.stop], a, boundary)
    return torch.cat([pre, seq], 1), tuple(h.detach() for h in boundary)


@torch.no_grad()
def access(r, z, width):
    """Sum marginal responses across all contributing divide-hours.

    A uniform +epsilon shift of the signed depths affects open heads only.
    Each open head uses its active layer. Separate within-week and previously
    generated signals at the target outlet. All coefficients are nonnegative.
    """
    first, second = (math.sqrt(a * b) for a, b in zip(RATES, RATES[1:]))
    prefix = r.prefix
    n = width + prefix
    x = z[:, -n:].to(r.spectrum.real.dtype)
    open_ = x >= 0
    g = torch.stack((open_ & (x <= first), (x > first) & (x <= second), x > second)).to(
        x
    )
    older = g.clone()
    older[:, :, prefix:] = 0
    spec = torch.fft.rfft(torch.stack([g, older]), n=r.size)
    full = torch.fft.irfft((spec * r.spectrum).sum(1), n=r.size)
    gain = (r.weights @ full[:, :, prefix:n].double()).squeeze(1)
    assert torch.isfinite(gain).all() and gain.min() > -1e-10
    # Does any signed local prediction in this 336-hour causal range
    # have an open head, regardless of the size of its kernel coefficient?
    any_open = open_.any(0).unfold(0, prefix + 1, 1).any(1)
    current = gain[0] - gain[1]
    assert gain[0].shape == any_open.shape == (width,)
    return gain[0], current, any_open


class Gauge:
    def __init__(self, study, taps):
        self.s = study
        self.id = study.camels_source["gauge_id"]
        self.weights = upstream_weights([study])
        self.divides = study.domain.network.divide_ids
        self.r = TravelProjection(self.weights, taps, WIDTH)
        self.y = study.observed_depth()[0, : study.train.stop]
        train = self.y[study.train]
        self.scale = train[train.isfinite()].std(unbiased=False) + 0.05
        self.count = int(train.isfinite().sum())
        self.windows = tr._training_windows(study.train)
        self.coefficient = len(self.windows) / (8 * self.count * self.scale.square())
        assert len(self.windows) == 522
        assert len(self.divides) == self.weights.shape[1] == taps.shape[1]
        self.locals = {}
        self.weekly = []

    def score(self, z, cut):
        y = self.y[cut]
        x = z.clamp_min(0)
        q = self.r(x, cut.stop - cut.start)[0]
        err = (q - y).masked_fill(~y.isfinite(), 0)
        return x, q, self.coefficient * err.square().sum()

    @torch.no_grad()
    def metrics(
        self,
        w,
        draw,
        z,
        x,
        q,
        dx,
        dz,
        out_std,
        norm=None,
        head_gradient=None,
        head_inputs=None,
    ):
        cut = self.windows[w - 1]
        y = self.y[cut]
        valid = y.isfinite()
        assert bool(valid.any())
        n = int(valid.sum())
        positive = valid & (y > 0)
        obs = y[valid]
        error = (q - y).masked_fill(~valid, 0)
        lam = 2 * self.coefficient * error
        signed = torch.where(z >= 0, dx, 0.0)
        torch.testing.assert_close(signed, dz, rtol=0, atol=0)
        gain, now, open_ = access(self.r, z, len(y))
        # Sum of signed-output derivatives equals the directional
        # derivative from independently opening all active paths together.
        check = (gain * lam).sum()
        magnitude = (gain.abs() * lam.abs()).sum()
        check_error = (check - dz.double().sum()).abs()
        # FFT round-off can dominate when only negligible taps survive.
        assert check_error < 2e-6 * magnitude + 1e-11
        abs_dx = dx.double().abs()
        abs_dz = dz.double().abs()
        current = abs_dz[:, -len(y) :]
        zero = bool((abs_dz == 0).all())
        head_bias = float(dz.double().sum() * out_std)
        if norm is not None:
            assert zero == (norm == 0)
            assert head_gradient is not None
            assert (
                abs(head_bias - head_gradient)
                < 1e-5 * float(abs_dz.sum() * out_std) + 1e-10
            )
        weight_witness = 0.0
        if not zero and head_bias == 0.0 and norm is None:
            # Opposing signed derivatives can cancel in the scalar bias.
            # Use the actual masked head features to verify the weight row.
            assert head_inputs is not None
            h = torch.cat(head_inputs, 1).double()
            witness = (h * dz.double().unsqueeze(-1)).sum((0, 1)) * out_std
            weight_witness = float(witness.norm())
            print(
                "zero scalar bias",
                self.id,
                w,
                "signed L1",
                float(abs_dz.sum()),
                "head weight norm",
                weight_witness,
                flush=True,
            )
            assert weight_witness > 0.0
        closed = bool((z[:, -(len(y) + self.r.prefix) :] < 0).all())
        silent = bool((x[:, -len(y) :] == 0).all())
        quiet = bool((current == 0).all())
        dry_q = q.abs() <= TINY
        weak = gain <= GAIN
        depth = float(obs.sum())
        loss = float(self.coefficient * error.square().sum())
        self.weekly.append(
            {
                "gauge": self.id,
                "week": w,
                "draw": draw,
                "valid": n,
                "wet_hours": int(positive.sum()),
                "depth": depth,
                "loss": loss,
                "q_total": float(q[valid].sum()),
                "q_sse": float(error.square().sum()),
                "silent": int(silent),
                "closed": int(closed),
                "zero": int(zero),
                "exact_residual": int((error == 0).all()),
                "zero_before_clamp": int((dx == 0).all()),
                "no_current_credit": int(quiet),
                "l1_before": float(abs_dx.sum()),
                "l1_passed": float(abs_dz.sum()),
                "l1_now": float(current.sum()),
                "head_bias": head_bias,
                "weight_witness": weight_witness,
                "norm": norm,
                "access_error": float(check_error),
                "wet_zero_flow": int((positive & dry_q).sum()),
                "wet_closed": int((positive & ~open_).sum()),
                "wet_closed_depth": float(y[positive & ~open_].sum()),
                "wet_weak_route": int((positive & open_ & weak).sum()),
                "wet_weak_route_depth": float(y[positive & open_ & weak].sum()),
                "wet_weak_route_dry": int((positive & open_ & weak & dry_q).sum()),
                "wet_prior_only": int((positive & ~weak & (now <= GAIN)).sum()),
                "wet_weak": int((positive & weak).sum()),
                "wet_weak_depth": float(y[positive & weak].sum()),
                "min_gain": float(gain[valid].min()),
            }
        )
        # Aggregate per-divide data across observed gauge-weeks. Each
        # watershed has one outlet. A divide can be silent with a wet gauge.
        table = self.locals.setdefault(draw, {})

        def add(name, x):
            if name not in table:
                table[name] = np.zeros(len(self.divides))
            table[name] += x.numpy() if torch.is_tensor(x) else x

        all_zero = (abs_dz == 0).all(1)
        no_now = (current == 0).all(1)
        closed_local = (z[:, -(len(y) + self.r.prefix) :] < 0).all(1)
        add("observed", 1)
        add("positive", int(depth > 0))
        add("n_zero", all_zero)
        add("n_zero_wet", all_zero & (depth > 0))
        add("n_closed_wet", closed_local & (depth > 0))
        add("n_prior_wet", no_now & ~all_zero & (depth > 0))
        add("depth", depth)
        add("depth_zero", all_zero * depth)
        add("l1_before", abs_dx.sum(1))
        add("l1_passed", abs_dz.sum(1))
        add("l1_now", current.sum(1))

    def divide_rows(self):
        for draw, values in self.locals.items():
            for i, divide in enumerate(self.divides):
                yield {
                    "gauge": self.id,
                    "divide": divide,
                    "area_fraction": float(self.weights[0, i]),
                    "draw": draw,
                    **{k: z[i] for k, z in values.items()},
                }


def fixed(model, g, seed):
    s = g.s
    x = s.domain.forcing
    a = s.domain.attributes
    state = warm(model, s, g.windows[0].start - PRIOR)
    model.eval()
    params = tuple(model.parameters())
    features = []

    def capture(_, args):
        features.append(args[0].detach())

    hook = model.network.dropout.register_forward_pre_hook(capture)
    rng = torch.Generator().manual_seed(seed)
    try:
        for w, cut in enumerate(g.windows, 1):
            with torch.set_grad_enabled(bool(g.y[cut].isfinite().any())):
                signed, state = overlap(model, x, a, cut, state)
                h = torch.cat(features, dim=1)
                features.clear()
                if not torch.is_grad_enabled():
                    continue
                depth, q, loss = g.score(signed, cut)
                dx, dz, *grad = torch.autograd.grad(loss, (depth, signed, *params))
                norm = float(torch.cat([t.flatten() for t in grad]).double().norm())
                idx = next(
                    i for i, p in enumerate(params) if p is model.network.head.bias
                )
                g.metrics(
                    w,
                    0,
                    signed,
                    depth,
                    q,
                    dx,
                    dz,
                    model.output_std,
                    norm,
                    float(grad[idx].item()),
                )
                for sample in range(1, DROP_SAMPLES + 1):
                    with torch.no_grad():
                        keep = torch.rand(h.shape, generator=rng) >= 0.1
                        masked = h * (keep.float() / 0.9)
                        z = (
                            model.network.head(masked).squeeze(-1) * model.output_std
                            + model.output_mean
                        )
                    z.requires_grad_()
                    local, out, obj = g.score(z, cut)
                    du, dv = torch.autograd.grad(obj, (local, z))
                    g.metrics(
                        w,
                        sample,
                        z,
                        local,
                        out,
                        du,
                        dv,
                        model.output_std,
                        head_inputs=[masked],
                    )
    finally:
        hook.remove()


def save(prefix, gauges, fields):
    a = pd.DataFrame([r for g in gauges for r in g.weekly]).assign(**fields)
    b = pd.DataFrame([r for g in gauges for r in g.divide_rows()]).assign(**fields)
    assert a.gauge.nunique() == 8 and b["divide"].nunique() == 116
    for label, data in [("weekly", a), ("divides", b)]:
        data.to_csv(
            HERE / f"{prefix}_{label}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
    return a, b


def checkpoint(path, values):
    # This temporary recovery file contains only the current CPU pilot.
    temp = path.with_suffix(".pending")
    torch.save(values, temp)
    temp.replace(path)


def pack(g):
    return {
        "id": g.id,
        "weeks": g.weekly,
        "locals": {
            n: {k: torch.from_numpy(x) for k, x in v.items()}
            for n, v in g.locals.items()
        },
    }


def restore(g, row):
    assert g.id == row["id"]
    g.weekly = row["weeks"]
    g.locals = {
        n: {k: x.numpy() for k, x in v.items()} for n, v in row["locals"].items()
    }


def archive(epoch, resume):
    begin = monotonic()
    path = HERE / f".frozen_{epoch}.pt"
    prior = torch.load(path, map_location="cpu", weights_only=True) if resume else []
    pairs, model = setup()
    model.load_state_dict(
        torch.load(RUN / f"pass{epoch}.pt", map_location="cpu", weights_only=True)
    )
    original = pd.read_csv(RUN / "screen.csv", dtype={"gauge": str})
    gauges = []
    checks = []
    for k, (study, taps) in enumerate(pairs):
        g = Gauge(study, taps)
        if k < len(prior):
            restore(g, prior[k])
        else:
            fixed(model, g, 6553 + 107 * k)
            prior.append(pack(g))
            checkpoint(path, prior)
        gauges.append(g)
        df = pd.DataFrame(g.weekly)
        d = df[df.draw == 0]
        y = g.y[study.train]
        y = y[y.isfinite()]
        assert d.valid.sum() == len(y)
        bias = 100 * (d.q_total.sum() / float(y.sum()) - 1)
        nse = 1 - d.q_sse.sum() / float((y - y.mean()).square().sum())
        ref = original[
            (original.period == "fit")
            & (original.pass_count == epoch)
            & (original.gauge == g.id)
        ]
        assert len(ref) == 1
        checks.append(
            {
                "gauge": g.id,
                "pass_count": epoch,
                "bias": bias,
                "nse": nse,
                "bias_delta": bias - ref.bias.item(),
                "nse_delta": nse - ref.nse.item(),
            }
        )
        print(
            epoch,
            k + 1,
            g.id,
            len(d),
            int(d.zero.sum()),
            round(nse, 5),
            round(monotonic() - begin, 1),
            flush=True,
        )
    save(f"frozen_{epoch}", gauges, {"path": "frozen", "pass_count": epoch})
    pd.DataFrame(checks).to_csv(
        HERE / f"frozen_{epoch}_screen.csv", index=False, float_format="%.12g"
    )
    path.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epoch", choices=[3, 7, 10, 14], type=int)
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(1)
    archive(opts.epoch, opts.resume)


if __name__ == "__main__":
    main()
