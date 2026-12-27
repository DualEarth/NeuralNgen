"""CPU pilot test of shared descent on the current week's gauge losses.

A candidate changes the applied parameter step only. The two moment vectors
remain those of clipped Adam on the actual trajectory. Each update uses the
current target only. The next week's labels enter the diagnostics after all
candidates are fixed. No optimizer reads them there.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from panels import PANELS, PLAN, panel_case
from scipy.optimize import minimize, nnls

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import new_regional_model
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.travel import TravelProjection

OUT = Path(__file__).resolve().parent / "updates"
WIDTH = 168
CONTEXT = 336
RATE = 0.002
OFFSET = 0.05
MARGIN = 0.2


def closest_step(g, d):
    """Constrain a positive decrement d to acute angles with rows of g.

    A is the set of normalized loss gradients. The minimum-length vector q
    in their convex hull obeys a_i q >= ||q||² at the solution, by the
    directional derivative along a_i - q. Thus q/||q|| is a common descent
    direction when q is nonzero. Use 20% of its achieved worst-case cosine
    as a margin on the unit Adam decrement. The second optimization is the
    Euclidean projection onto these half spaces through a small dual system.
    """
    assert g.ndim == 2 and d.shape == (g.shape[1],)
    if not len(g) or np.linalg.norm(d) == 0:
        return d.copy(), 0.0, 0.0
    A = g / np.linalg.norm(g, axis=1, keepdims=True)
    H = A @ A.T
    guess = np.ones(len(A)) / len(A)
    res = minimize(
        lambda v: 0.5 * v @ H @ v,
        guess,
        jac=lambda v: H @ v,
        bounds=[(0.0, 1.0)] * len(A),
        method="SLSQP",
        constraints=[
            {
                "type": "eq",
                "fun": lambda v: v.sum() - 1.0,
                "jac": lambda v: np.ones_like(v),
            }
        ],
        options={"ftol": 1.0e-13, "maxiter": 250},
    )
    assert res.success, res.message
    v = res.x
    q = v @ A
    size = np.linalg.norm(q)
    gap = float(size**2 - (A @ q).min())
    assert gap < 1.0e-6
    lower = max(0.0, float((A @ q).min()) / size) if size > 1.0e-10 else 0.0
    margin = MARGIN * lower
    # Scale the Adam direction to unit norm before projection.
    D = np.linalg.norm(d)
    b = d / D
    h = A @ b - margin
    if h.min() >= 0:
        return d.copy(), lower, gap
    # Dual objective 0.5 lambda' H lambda + h' lambda for lambda >= 0.
    # A small ridge stabilizes a Gram matrix with parallel or opposing rows.
    L = np.linalg.cholesky(H + np.eye(len(A)) * 1.0e-12)
    lam, _ = nnls(L.T, -np.linalg.solve(L, h), maxiter=500)
    corrected = b + lam @ A
    assert (A @ corrected).min() >= margin - 1.0e-6
    corrected /= max(1.0, np.linalg.norm(corrected))
    return corrected * D, lower, gap


def checks():
    g = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    d = np.array([0.6, -0.8, 0.0])
    p, r, _ = closest_step(g, d)
    np.testing.assert_allclose(r, 1 / np.sqrt(2), atol=1.0e-9)
    np.testing.assert_allclose(p, [0.6, MARGIN * r, 0.0], atol=1.0e-9)
    for h in (g[[0, 1, 0]], np.r_[g, -g], g[:0], g[:1]):
        p, _, _ = closest_step(h, d)
        assert np.linalg.norm(p) <= np.linalg.norm(d) + 1.0e-8
        assert (h @ p >= -1.0e-8).all()


def flatten(arrays):
    return torch.cat([a.detach().flatten() for a in arrays])


@torch.no_grad()
def assign(params, theta):
    offset = 0
    for p in params:
        p.copy_(theta[offset : offset + p.numel()].view_as(p))
        offset += p.numel()
    assert offset == len(theta)


class Data:
    def __init__(self, separate=False):
        plan = json.loads(PLAN.read_text())
        ids = PANELS["pilot"][0]
        assert set(ids) <= plan["train"].keys()
        assert not set(ids) & plan["holdout"].keys()
        pairs = [panel_case(plan["train"][g], g, "year") for g in ids]
        self.studies = tuple(s for s, _ in pairs)
        self.gauges = ids
        self.first = self.studies[0]
        self.p = self.first.train
        self.v = self.first.validation
        self.w = tr._training_windows(self.p)
        assert len(self.w) == 52 and len(ids) == 8
        assert all(k.stop - k.start == WIDTH for k in self.w)
        self.weights = upstream_weights(self.studies)
        self.index = [torch.where(row > 0)[0] for row in self.weights]
        self.weather = torch.cat(
            [s.domain.forcing[:, : self.v.stop] for s in self.studies]
        )
        self.attr = torch.cat([s.domain.attributes for s in self.studies])
        self.labels = torch.cat(
            [s.observed_depth()[:, : self.v.stop] for s in self.studies]
        )
        y = self.labels[:, self.p]
        self.count = y.isfinite().sum(1)
        self.scale = (
            torch.stack([z[z.isfinite()].std(unbiased=False) for z in y]) + OFFSET
        )
        self.r = TravelProjection(
            self.weights, torch.cat([t for _, t in pairs], 1), WIDTH
        )
        self.separate = separate
        if separate:
            self.single = [
                TravelProjection(self.weights[j : j + 1, self.index[j]], taps, WIDTH)
                for j, (_, taps) in enumerate(pairs)
            ]

    def single_gradients(self, model, cut, state, valid, params, size):
        """Exploit independent watersheds, keeping the same updates and ordering.

        The full-batch optimizer step stays unchanged. To estimate the constraint
        directions alone, run the exact subset of one gauge's upstream rows.
        Dropout must be disabled to match the joint forward map.
        """
        assert model.network.dropout.p == 0
        gradients = np.zeros((len(self.gauges), size))
        i, j = cut.start, cut.stop
        for g in np.flatnonzero(valid):
            idx = self.index[g]
            a = self.attr[idx]
            incoming = tuple(s[:, idx, :].contiguous() for s in state)
            left, boundary = model(
                self.weather[idx, i - CONTEXT : j - CONTEXT], a, incoming
            )
            right, _ = model(self.weather[idx, j - CONTEXT : j], a, boundary)
            local = torch.cat([left, right], 1)
            q = self.single[g](local, WIDTH)[0]
            y = self.labels[g, cut]
            error = (q - y).masked_fill(~y.isfinite(), 0) / self.scale[g]
            term = len(self.w) * error.square().sum() / self.count[g] / len(self.gauges)
            gradients[g] = flatten(torch.autograd.grad(term, params)).numpy()
        return gradients

    @torch.no_grad()
    def prefix(self, model, stop):
        model.eval()
        state = None
        for cut in tr._chunks(0, stop):
            _, state = model(self.weather[:, cut], self.attr, state)
        return state

    def objective(self, q, cut):
        y = self.labels[:, cut]
        r = (q - y).masked_fill(~y.isfinite(), 0) / self.scale[:, None]
        return len(self.w) * r.square().sum(1) / self.count / len(self.gauges)

    def current(self, model, cut, state):
        i, j = cut.start, cut.stop
        x, state = model(self.weather[:, i - CONTEXT : j - CONTEXT], self.attr, state)
        z, tail = model(self.weather[:, j - CONTEXT : j], self.attr, state)
        local = torch.cat([x, z], 1)
        flow = self.r(local, WIDTH)
        return self.objective(flow, cut), tuple(t.detach() for t in state), z, tail

    @torch.no_grad()
    def diagnose(self, model, cut, state):
        model.eval()
        value, _, z, tail = self.current(model, cut, state)
        future = slice(cut.stop, cut.stop + WIDTH)
        p, _ = model(self.weather[:, future], self.attr, tail)
        q2 = self.r(torch.cat([z, p], 1), WIDTH)
        new = self.objective(q2, future)
        return np.stack([value.numpy(), new.numpy()]), z[:, -WIDTH:].numpy()

    @torch.no_grad()
    def metrics(self, model):
        model.eval()
        state = None
        rows = []
        out = []
        for cut in tr._chunks(0, self.v.stop):
            q, state = model(self.weather[:, cut], self.attr, state)
            out.append(q)
        local = torch.cat(out, 1)
        for role, period in [("fit", self.p), ("future", self.v)]:
            flow = torch.cat(
                [
                    self.r(local[:, s.start - CONTEXT : s.stop], WIDTH)
                    for s in tr._chunks(period.start, period.stop)
                ],
                1,
            )
            for j, g in enumerate(self.gauges):
                y = self.labels[j, period]
                valid = y.isfinite()
                z = flow[j, valid]
                y = y[valid]
                mse = float((y - z).square().mean())
                nse = 1 - mse / float(y.var(unbiased=False))
                bias = 100 * float((z.sum() - y.sum()) / y.sum())
                rows.append(
                    {
                        "period": role,
                        "gauge": g,
                        "valid": len(y),
                        "nse": nse,
                        "bias_pct": bias,
                        "passed": int(nse >= 0.5 and abs(bias) <= 25),
                        "loss": mse / float(self.scale[j]) ** 2,
                        "inactive": int(
                            (local[self.index[j], period].sum(1) == 0.0).sum()
                        ),
                    }
                )
        return rows


def unit(a):
    z = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, z, out=np.zeros_like(a), where=z > 0)


def trial(d, model, opt, cut, state, mode, refresh):
    params = tuple(model.parameters())
    model.train()
    opt.zero_grad(set_to_none=True)
    start = flatten(params)
    values, carry, _z, _tail = d.current(model, cut, state)
    valid = d.labels[:, cut].isfinite().sum(1).numpy()
    baseline = mode == "dropout"
    G = np.zeros((len(d.gauges), len(start)))
    check = {}
    if not baseline and d.separate:
        t = monotonic()
        G = d.single_gradients(model, cut, state, valid, params, len(start))
        check["separate_s"] = monotonic() - t
    if not baseline and (not d.separate or refresh or cut.start == d.p.start):
        t = monotonic()
        dense = np.zeros_like(G)
        for j in np.flatnonzero(valid):
            dense[j] = flatten(
                torch.autograd.grad(values[j], params, retain_graph=True)
            ).numpy()
        check["dense_s"] = monotonic() - t
        if d.separate:
            check["relative_delta"] = np.linalg.norm(G - dense) / max(
                np.linalg.norm(dense), 1.0e-12
            )
            ok = np.linalg.norm(dense, axis=1) > 1.0e-10
            if ok.any():
                check["min_direction_cosine"] = np.min(
                    (unit(G[ok]) * unit(dense[ok])).sum(1)
                )
        else:
            G = dense
    values.sum().backward()
    objective = flatten([p.grad for p in params]).double().numpy()
    grad_err = np.linalg.norm(objective - G.sum(0)) / max(
        np.linalg.norm(objective), 1.0e-12
    )
    if not baseline:
        assert grad_err < (5.0e-4 if d.separate else 1.0e-4), grad_err
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    opt.step()
    raw = flatten(params)
    decrement = (start.double() - raw.double()).numpy()
    norms = np.linalg.norm(G, axis=1)
    active = norms > max(1.0e-12, 1.0e-7 * norms.max())
    support = active & (valid >= WIDTH // 2)
    new, radius, gap = closest_step(G[support], decrement)
    N = np.linalg.norm(decrement)
    ratio = np.linalg.norm(new) / N if N else 1.0
    choice = {"adam": raw}
    if not baseline:
        choice["projected"] = (start.double() - torch.from_numpy(new)).float()
    if mode == "adam" and not d.separate:
        for name, step in [
            ("matched", decrement * ratio),
            ("quarter_adam", decrement * 0.25),
            ("quarter_projected", new * 0.25),
        ]:
            choice[name] = (start.double() - torch.from_numpy(step)).float()
    to_apply = choice["projected" if mode == "projected" else "adam"]
    telemetry = {
        **check,
        "grad_norm": norm,
        "delta_norm": N,
        "projection_ratio": ratio,
        "radius": radius,
        "kkt_gap": gap,
        "minimum_gradient": float(norms.min()),
        "max_gradient": float(norms.max()),
        "grad_discrepancy": grad_err if not baseline else np.nan,
        "constrained": int(support.sum()),
        "active": int(active.sum()),
        "valid": int((valid > 0).sum()),
        "raw_projected_cosine": float(unit(new) @ unit(decrement)),
    }
    assign(params, start)
    rng = torch.get_rng_state()
    states = {"carry": state}
    if refresh:
        states["refreshed"] = d.prefix(model, cut.start - CONTEXT)
    base = {k: d.diagnose(model, cut, h) for k, h in states.items()}
    if not baseline:
        np.testing.assert_allclose(
            base["carry"][0][0], values.detach().numpy(), atol=1.0e-12, rtol=1.0e-8
        )
    details = []
    for name, theta in choice.items():
        assign(params, theta)
        applied = (start.double() - theta.double()).numpy()
        pred = G @ applied
        cos = unit(G) @ unit(applied)
        for tag, h in states.items():
            score, local = d.diagnose(model, cut, h)
            left, x = base[tag]
            for j, g in enumerate(d.gauges):
                ix = d.index[j].numpy()
                after = float(score[0, j])
                details.append(
                    {
                        "gauge": g,
                        "method": name,
                        "state": tag,
                        "labels": int(valid[j]),
                        "following_labels": int(
                            d.labels[j, cut.stop : cut.stop + WIDTH].isfinite().sum()
                        ),
                        "grad_norm": float(norms[j]) if not baseline else np.nan,
                        "predicted_reduction": float(pred[j])
                        if not baseline and tag == "carry"
                        else np.nan,
                        "gradient_cosine": float(cos[j])
                        if not baseline and tag == "carry"
                        else np.nan,
                        "supported": int(support[j]),
                        "active": int(active[j]),
                        "before": float(left[0, j]),
                        "after": after,
                        "before_next": float(left[1, j]),
                        "after_next": float(score[1, j]),
                        "dry_fraction": float((x[ix] == 0).mean()),
                        "changed": float((x[ix] != local[ix]).mean()),
                        "dead": int((x[ix].sum(1) == 0).sum()),
                        "all_dry": int((x[ix] == 0).all()),
                    }
                )
    assert torch.equal(rng, torch.get_rng_state())
    assign(params, to_apply)
    return telemetry, details, carry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["adam", "projected", "dropout"])
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--weeks", type=int, default=52)
    p.add_argument(
        "--separate",
        action="store_true",
        help="Compute one local derivative per disjoint catchment group",
    )
    opts = p.parse_args()
    torch.set_num_threads(1)
    checks()
    begin = monotonic()
    d = Data(opts.separate)
    torch.random.default_generator.manual_seed(opts.seed)
    model = new_regional_model(d.studies)
    model.network.dropout.p = 0.1 if opts.mode == "dropout" else 0.0
    opt = torch.optim.Adam(model.parameters(), lr=RATE)
    state = d.prefix(model, d.p.start - CONTEXT)
    core, steps, records = [], [], []
    for week, cut in enumerate(d.w[: opts.weeks], 1):
        refresh = week in [13, 26, 39, 52]
        meta = {"seed": opts.seed, "path": opts.mode, "week": week}
        t = monotonic()
        info, detail, state = trial(d, model, opt, cut, state, opts.mode, refresh)
        rows = {**meta, **info, "seconds": monotonic() - t}
        core.append(rows)
        steps.extend({**meta, **r} for r in detail)
        if week in (1, 2, 3, 5, 10, 13, 20, 26, 30, 39, 45, 52):
            print(
                opts.mode,
                week,
                len(detail),
                round(info["radius"], 4),
                int(info["constrained"]),
                round(monotonic() - begin, 1),
                flush=True,
            )
        if week in [13, 26, 39, 52]:
            metrics = d.metrics(model)
            records.extend({**meta, **r} for r in metrics)
            print(
                pd.DataFrame(metrics)
                .groupby("period")
                .agg(
                    loss=("loss", "mean"),
                    nse=("nse", "median"),
                    passed=("passed", "sum"),
                ),
                flush=True,
            )
    if opts.weeks == 52:
        OUT.mkdir(exist_ok=True)
        for label, data in [("weeks", core), ("gauge", steps), ("frozen", records)]:
            frame = pd.DataFrame(data)
            frame.to_csv(
                OUT / f"{opts.mode}_{opts.seed}_{label}.csv.gz",
                index=False,
                float_format="%.12g",
                compression={"method": "gzip", "mtime": 0},
            )


if __name__ == "__main__":
    main()
