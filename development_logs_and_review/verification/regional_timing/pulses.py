"""Branch frozen trajectories at weather-selected hours and add 2 mm of warm rain."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch
from measure import real_paths
from serial_channel import kernel, structure
from teacher import rainfall_runoff
from timing_data import CUTS, END, HERE, REAL_CUT, checksum, folder, load_weights, read

from neuralngen.distributed.routing import SaintVenant

PULSE = 2.0
SPAN = 96


def anchors(c, real):
    # Use the original regional mean in both synthetic weather treatments.
    rain = c.direct(c.weather[:, :, 0]).round(9)
    temp = c.weather[:, :, 1].min(axis=0)
    selections = []
    for label, interval in ({"fit": REAL_CUT} if real else CUTS).items():
        target = max(1, round((interval.stop - interval.start) * 8 / (365.25 * 24)))
        valid = (rain > 0) & (temp >= 276.15)
        valid[: interval.start] = False
        valid[interval.stop - SPAN + 1 :] = False
        indices = np.flatnonzero(valid)
        count = 0
        for t in indices[np.argsort(-rain[indices], kind="stable")]:
            if all(abs(t - a["hour"]) >= 168 for a in selections):
                selections.append(
                    {
                        "gauge": c.gauge,
                        "period": label,
                        "hour": int(t),
                        "utc": str(c.utc[t].astype("datetime64[h]")),
                        "rain_mm": rain[t],
                        "temp_k": temp[t],
                    }
                )
                count += 1
                if count == target:
                    break
        assert count == target
    return sorted(selections, key=lambda row: row["hour"])


def teacher_branches(c, probes):
    n = len(probes)
    weather = np.repeat(c.weather[None], n, axis=0)
    for j, probe in enumerate(probes):
        weather[j, :, probe["hour"], 0] += PULSE
    levels, _, balance = rainfall_runoff(
        weather.reshape(-1, len(c.utc), 2), np.tile(c.attributes, (n, 1))
    )
    levels = levels.reshape(n, len(c.network), -1)
    assert balance < 1e-8
    changes = []
    for fields, q in zip(probes, levels):
        t = fields["hour"]
        np.testing.assert_array_equal(q[:, :t], c.truth[:, :t])
        changes.append(q[:, t : t + SPAN])
    return c.truth, changes


@torch.no_grad()
def student_branches(cases, model, events, split):
    """Branch from each baseline recurrent state, retaining the usual 504 h order."""
    x = torch.from_numpy(np.concatenate([c.weather for c in cases]))
    a = torch.from_numpy(np.concatenate([c.attributes for c in cases]))
    state = None
    baseline = []
    responses = {c.gauge: [] for c in cases}
    boundary = np.cumsum([0] + [len(c.network) for c in cases])
    pending = sorted(
        (p["hour"], j) for j, c in enumerate(cases) for p in events[c.gauge]
    )
    index = 0
    for begin, end in ((0, split), (split, x.shape[1])):
        for start in range(begin, end, 504):
            end_time = min(start + 504, end)
            while index < len(pending) and pending[index][0] < end_time:
                t, j = pending[index]
                assert t >= start
                section = slice(boundary[j], boundary[j + 1])
                # Replay the part of the present chunk up to the pulse.
                st = tuple(s[:, section].contiguous() for s in state)
                if t > start:
                    _, st = model(x[section, start:t], a[section], st)
                inputs = x[section, t : t + SPAN].clone()
                regular, _ = model(inputs, a[section], st)
                inputs[:, 0, 0] += PULSE
                changed, _ = model(inputs, a[section], st)
                responses[cases[j].gauge].append((t, regular.numpy(), changed.numpy()))
                index += 1
            q, state = model(x[:, start:end_time], a, state)
            baseline.append(q)
    assert index == len(pending)
    base = torch.cat(baseline, dim=1).numpy()
    results = {}
    for j, c in enumerate(cases):
        local = base[boundary[j] : boundary[j + 1]]
        changed = []
        errors = []
        for t, regular, perturbed in responses[c.gauge]:
            comparison = local[:, t : t + SPAN]
            errors.append(np.abs(regular - comparison).max())
            # Preserve the exact baseline outside branches. This small re-batching
            # difference is tracked independently of the signal.
            changed.append(perturbed)
        results[c.gauge] = (local, changed, max(errors))
    return results


class FiniteVolume:
    """Serial nonlinear kernel with explicit state snapshots for the paired branches."""

    def __init__(self, c, *, proposal_factor=1.0):
        self.solver = SaintVenant(c.network, proposal_factor=proposal_factor)
        self.geometry = structure(self.solver)
        self.cells = len(self.solver.dx)
        self.factors = np.asarray(c.network.area_km2) / 3.6
        self.terminal = self.solver.terminal.numpy()
        self.kernel = kernel()
        self.max_balance = 0.0

    def segment(self, local, initial):
        x = np.ascontiguousarray(local.T * self.factors, dtype=np.float64)
        n = len(x)
        assert n > 0 and np.isfinite(x).all() and x.min() >= 0
        out = np.zeros_like(x)
        state = np.zeros((n + 1, 2, self.cells))
        state[0] = initial
        steps = np.zeros(n, dtype=np.int32)
        tape = np.zeros((2 * self.cells, 15))
        self.kernel(
            self.cells,
            len(self.factors),
            n,
            3600.0,
            self.solver.proposal_factor,
            0,
            *self.geometry,
            x,
            state,
            out,
            steps,
            tape,
            None,
            None,
            None,
            None,
            None,
        )
        assert steps.min() > 0 and np.isfinite(out).all() and np.isfinite(state).all()
        q = out[:, self.terminal].sum(axis=1)
        storage = (
            (self.solver.area(torch.from_numpy(state[:, 0])) * self.solver.dx)
            .sum(1)
            .numpy()
        )
        balance = (x.sum(1) - q) * 3600.0 - np.diff(storage)
        assert np.all(np.abs(balance) < 1e-6 + 1e-10 * np.maximum(q, x.sum(1)) * 3600.0)
        self.max_balance = max(self.max_balance, np.max(abs(balance)))
        self.last_steps = steps
        return q / self.factors.sum(), state

    def branches(self, local, probes, changed):
        state = np.zeros((2, self.cells))
        out = []
        perturbations = []
        for start in range(0, local.shape[1], 1008):
            q, states = self.segment(local[:, start : start + 1008], state)
            for info, pulse in zip(probes, changed):
                t = info["hour"]
                if start <= t < start + len(q):
                    altered, _ = self.segment(pulse, states[t - start])
                    perturbations.append(altered)
            state = states[-1].copy()
            out.append(q)
        assert len(perturbations) == len(probes)
        return np.concatenate(out), perturbations


def response(delta):
    y = np.asarray(delta, dtype=float)
    assert y.shape == (SPAN,) and np.isfinite(y).all()
    positive = np.maximum(y, 0.0)
    amount = positive.sum()
    peak = positive.max()
    total = np.sum(y)
    visible = peak > 1e-5
    return {
        "net_mm": total,
        "positive_mm": amount,
        "negative_mm": amount - total,
        "peak_mm_h": peak,
        "peak_h": np.argmax(y) if visible else np.nan,
        "half_h": np.searchsorted(positive.cumsum(), 0.5 * amount)
        if visible
        else np.nan,
        "centroid_h": (np.arange(SPAN) @ positive) / amount if visible else np.nan,
        "concentration": peak / amount if visible else np.nan,
    }


def main(args):
    torch.set_num_threads(1)
    real = args.scenario == "real"
    k = args.checkpoint
    seed = args.seed
    if real:
        paths, seed = real_paths(args.models, k)
    else:
        paths = [
            folder(args.scenario) / f"{kind}_{seed}_{k}.pt"
            for kind in ("identity", "layers")
        ]
    tag = f"{args.scenario}_{seed}_{k}"
    cases = read(args.scenario)
    events = {c.gauge: anchors(c, real) for c in cases}
    hashes = pd.read_csv(
        HERE / f"{tag}_hydraulics.csv", dtype={"gauge": str}
    ).set_index(["input", "gauge"])
    start = monotonic()
    results = {}
    for method, path in zip(("identity", "layers"), paths):
        model = load_weights(path)
        results[method] = student_branches(
            cases, model, events, REAL_CUT.stop if real else END
        )
        print("inference", method, round(monotonic() - start, 1), flush=True)
    records = []
    audits = []
    for c in cases:
        g = c.gauge
        probes = events[g]
        if not real:
            results["truth"] = {g: (*teacher_branches(c, probes), 0.0)}
        for method, output in results.items():
            local, changed, diff = output[g]
            fingerprint = hashes.loc[("twice" if method == "truth" else method, g)]
            assert checksum(local) == fingerprint.local_sha256
            entry = {
                "gauge": g,
                "method": method,
                "max_branch_diff_mm_h": diff,
                "local_hash": checksum(local),
            }
            if not real:
                solver = FiniteVolume(c)
                base, branches = solver.branches(local, probes, changed)
                if method == "truth":
                    np.testing.assert_allclose(base, c.outlet, rtol=1e-9, atol=1e-11)
                else:
                    assert checksum(base) == fingerprint.routed_sha256
                entry.update(
                    max_balance_m3=solver.max_balance, channel_hash=checksum(base)
                )
            audits.append(entry)
            for j, meta in enumerate(probes):
                t = meta["hour"]
                delta = c.direct(changed[j] - local[:, t : t + SPAN])
                observations = [("pooled", delta)]
                if not real:
                    observations.append(("outlet", branches[j] - base[t : t + SPAN]))
                for level, values in observations:
                    records.append(
                        {**meta, "method": method, "level": level, **response(values)}
                    )
        print(g, round(monotonic() - start, 2), flush=True)
    audit = pd.DataFrame(audits)
    print("maximum rebatching error", audit.max_branch_diff_mm_h.max())
    frame = pd.DataFrame(records)
    for label, table in (("pulses", frame), ("pulse_audit", audit)):
        table.to_csv(HERE / f"{tag}_{label}.csv", index=False, float_format="%.10g")
    keys = ["period", "level", "method"]
    print(
        frame.groupby(keys + ["gauge"])[
            ["peak_h", "half_h", "centroid_h", "peak_mm_h", "negative_mm", "net_mm"]
        ]
        .median()
        .groupby(level=keys)
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenario", choices=("replicated", "spatial", "real"))
    cli.add_argument("--models", nargs=2)
    cli.add_argument("--seed", type=int, default=101)
    cli.add_argument("--checkpoint", type=int, default=100)
    main(cli.parse_args())
