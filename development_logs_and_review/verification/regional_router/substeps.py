"""CPU-only trial of a more conservative proposal within the same CFL checks.

The event replay uses a common warm state. Every proposal keeps the accepted
step test and retry rule. The unit-factor replay must match the production
solver's event fluxes bit for bit. The gradient probe starts at the production
state just before peak runoff.
"""

import argparse
import csv
import time

import numpy as np
import torch
from events import (
    GAUGES,
    HERE,
    OUT,
    Recorder,
    SaintVenant,
    sources,
    storm,
    time_summary,
)
from summarize import differences

TRIALS = (
    "base",
    "safety999",
    "safety995",
    "safety990",
    "safety980",
    "safety950",
    "rising",
    "forecast",
)


class Proposal(Recorder):
    def __init__(self, network, trial):
        super().__init__(network)
        self.trial = trial
        self.factor = int(trial[6:]) / 1000 if trial.startswith("safety") else 1.0

    def _interval(self, h, u, lateral, seconds):
        # Concentrate on the time controller. The numerical flux and momentum
        # are those of the installed production CPU solver.
        source = lateral[self.reach] * self.fraction
        transport = torch.zeros_like(lateral)
        rate = self._rate(h, u)
        prior = rate
        elapsed = 0.0
        steps = 0
        while elapsed < seconds:
            factor = self.factor
            estimate = rate
            if self.trial == "rising" and rate > prior:
                factor = 0.99
            elif self.trial == "forecast":
                estimate += 1.5 * max(rate - prior, 0)
            dt = min(
                120.0, seconds - elapsed, factor * self.courant / max(estimate, 1e-12)
            )
            for _ in range(24):
                assert dt > 0 and steps < 100000
                hn, un, flux = self._step(h, u, source, dt)
                next_rate = self._rate(hn, un)
                if next_rate * dt <= self.courant * (1 + 1e-10):
                    break
                dt = 0.95 * self.courant / next_rate
            else:
                raise RuntimeError("CFL retries exhausted")
            h, u, prior, rate = hn, un, rate, next_rate
            transport = transport + dt * flux[self.last]
            elapsed += dt
            steps += 1
        return h, u, transport, steps


def gradients(ch, inputs, state):
    z = inputs.clone().requires_grad_()
    output = ch(z, state, recompute=True)
    total = output.discharge[ch.terminal].sum()
    total.backward()
    grad = z.grad
    with torch.no_grad():
        mean = (inputs * grad).sum() / inputs.sum()

        def flux(factor):
            return ch(inputs * factor, state).discharge[ch.terminal].sum()

        h = 1e-3
        fd = (flux(1 + h) - flux(1 - h)) / (2 * h * inputs.sum())
    return grad.numpy(), float(mean), float(fd)


def case(g, trial):
    return OUT / f"substeps_{g}_{trial}.npz"


def simulate(g, net, variants):
    if all(case(g, trial).exists() for trial in variants):
        return
    x, _, _ = storm(g, net)
    original = SaintVenant(net)
    warm = original(x[:, :168]).state
    peak = original(x[:, 168:192], warm).state
    with np.load(OUT / f"{g}_production.npz") as d:
        base = d["q"]
    for trial in variants:
        path = case(g, trial)
        if path.exists():
            continue
        channel = Proposal(net, trial)
        start = time.process_time()
        result = channel(x[:, 168:], warm)
        seconds = time.process_time() - start
        stats = time_summary(channel, result, 144)
        q = result.discharge[channel.terminal].sum(0).numpy()
        if trial == "base":
            np.testing.assert_array_equal(q, base)
        grad, directional, fd = gradients(channel, x[:, 192:204], peak)
        delta = differences(q, base)
        np.savez(
            path,
            q=q,
            grad=grad,
            directional=directional,
            fd=fd,
            cpu_seconds=seconds,
            **stats,
            **delta,
        )
        print(
            time.strftime("%H:%M:%S", time.gmtime()),
            g,
            trial,
            f"seconds={seconds:.2f} accepted={stats['steps']} retries={stats['retries']}",
            f"l1={delta['relative_l1_pct']:.6g}% gradient={directional:.6g} fd={fd:.6g}",
            flush=True,
        )


def collect(sites, variants):
    rows = []
    for g in sites:
        with np.load(case(g, "base")) as base:
            for trial in variants:
                with np.load(case(g, trial)) as d:
                    grad, reference = d["grad"], base["grad"]
                    diff = grad - reference
                    relative = np.linalg.norm(diff) / np.linalg.norm(reference)
                    cosine = np.sum(grad * reference) / (
                        np.linalg.norm(grad) * np.linalg.norm(reference)
                    )
                    work = (d["steps"] + d["retries"]) / (
                        base["steps"] + base["retries"]
                    )
                    rows.append(
                        {
                            "gauge": g,
                            "proposal": trial,
                            "avoided_trials_pct": 100 * (1 - work),
                            "cpu_time_saved_pct": 100
                            * (1 - d["cpu_seconds"] / base["cpu_seconds"]),
                            "gradient_relative_l2_pct": 100 * relative,
                            "gradient_cosine": cosine,
                            "adaptive_fd_relative_pct": 100
                            * (d["directional"] / d["fd"] - 1),
                            **{k: d[k].item() for k in d if d[k].ndim == 0},
                        }
                    )
    with (HERE / "substeps.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+", default=GAUGES)
    parser.add_argument("--trial", nargs="+", choices=TRIALS, default=TRIALS)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    nets = sources()
    if args.collect:
        collect(args.gauge, args.trial)
    else:
        for g in args.gauge:
            simulate(g, nets[g], args.trial)
