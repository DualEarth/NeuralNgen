"""Persistent OWP training with a separate hydraulic response for every divide."""

from __future__ import annotations

import math
import time
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from owp_diagnostics import RegionalStudy, SignalAudit, write_review
from owp_response import _evaluate, _open

from neuralngen.distributed import training as tr
from neuralngen.distributed import travel
from neuralngen.distributed.diagnostics import SKILL_SELECTION
from neuralngen.distributed.optimization import loss_contribution, upstream_weights
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

MILESTONES = (7, 10, 14)
CONTEXT = 336
RATE = 0.002
OFFSET = 0.05
DROPOUT = 0.1


def recipe():
    """Keep every numerical choice in the restart signature."""
    return {
        "version": 2,
        "evaluation_passes": list(MILESTONES),
        "selection": SKILL_SELECTION,
        "objective": "routed_gauge_depth_residual_mse",
        "context_hours": CONTEXT,
        "state": "chronological_overlap",
        "reference_mm_h": list(travel.RATES),
        "taps": travel.HORIZON,
        "proposal_factor": TRAINING_CFL_FACTOR,
        "training_offset_mm_h": OFFSET,
        "peak_rate": RATE,
        "dropout": DROPOUT,
        "schedule": "cosine_to_five_percent",
        "clip_norm": 1.0,
    }


def _responses(run, region, ck):
    """Commit the small stationary responses separately after each hydraulic solve."""
    path = run / "latest.pt"
    stored = ck.setdefault("travel", [])
    if len(stored) > len(region.studies) or (
        ck["passes"] and len(stored) != len(region.studies)
    ):
        raise ValueError("Inconsistent channel response checkpoint")
    for i, (s, system) in enumerate(zip(region.studies, region.systems)):
        if i == len(stored):
            start = time.monotonic()
            curves, stats = travel.calibrate(s, system.channel)
            stored.append(
                {"case": region.signatures[i], "curves": curves, "audit": stats}
            )
            tr._save(path, ck)
            print(
                f"Hydraulic responses {i + 1}/{len(region.studies)}, {s.gauges[0].location_id}, "
                f"{len(s.domain.network)} divides in {time.monotonic() - start:.1f}s",
                flush=True,
            )
        item = stored[i]
        if item["case"] != region.signatures[i] or item["curves"].shape != (
            len(travel.RATES),
            len(s.domain.network),
            travel.HORIZON,
        ):
            raise ValueError("Mismatched hydraulic response ordering")
    rows = [row for item in stored for row in item["audit"]]
    tr._write_csv(run / "travel_response.csv", pd.DataFrame(rows))
    return torch.cat([item["curves"] for item in stored], dim=1)


class Panel:
    """Simultaneous source gauges. Preserve the network's ordered divide rows."""

    def __init__(self, region, curves):
        data = region.studies
        device = region.device
        period = region.first.train
        if period.start < CONTEXT or CONTEXT < travel.HORIZON - 1:
            raise ValueError("Insufficient antecedent forcing for the routing history")
        if any(len(s.gauges) != 1 for s in data):
            raise ValueError("Regional OWP fitting requires one outlet per watershed")
        self.windows = tr._training_windows(period)
        self.attributes = torch.cat([s.domain.attributes for s in data]).to(device)
        # A broadcast CAMELS history has one physical row for all its
        # divides. Preserve per-divide rows for spatially varying products.
        rows, indices = [], []
        count = 0
        for study in data:
            x = study.domain.forcing[:, : period.stop]
            if x.stride(0) == 0:
                rows.append(x[:1])
                indices.extend([count] * len(x))
            else:
                rows.append(x)
                indices.extend(range(count, count + len(x)))
            count += len(rows[-1])
        self.weather = torch.cat(rows).to(device)
        self.weather_index = (
            None if count == len(indices) else torch.tensor(indices, device=device)
        )
        self.router = travel.TravelProjection(
            upstream_weights(data).to(device), curves, tr.CHUNK_HOURS
        )
        targets = torch.cat([s.observed_depth()[:, period] for s in data])
        valid = targets.isfinite()
        counts = valid.sum(1, keepdim=True)
        if not counts.all():
            raise ValueError("Every fitting gauge needs at least one observed hour")
        self.counts = counts.to(device)
        self.scale = (
            torch.stack(
                [y[mask].std(unbiased=False) for y, mask in zip(targets, valid)]
            )[:, None].to(device)
            + OFFSET
        )
        self.labels = []
        for w in self.windows:
            label = targets[:, w.start - period.start : w.stop - period.start]
            self.labels.append(label.to(device) if label.isfinite().any() else None)

    def forcing(self, cut):
        """Expand only the active window, in the same order as recurrent states."""
        x = self.weather[:, cut]
        if self.weather_index is None:
            return x
        return x.index_select(0, self.weather_index)

    @torch.no_grad()
    def initial_state(self, model):
        model.eval()
        state = None
        for step in tr._chunks(0, self.windows[0].start - CONTEXT):
            _, state = model(self.forcing(step), self.attributes, state)
        return state

    def advance(self, model, cut, state, *, observe=None):
        """Advance the carried boundary once, then recompute overlapping history.

        At target [a,b) the incoming state is just before a-CONTEXT. The
        next one is just before b-CONTEXT. Carrying the state at b would
        expose future weather when the next context is re-evaluated.
        """
        a, b = cut.start, cut.stop
        x = self.forcing(slice(a - CONTEXT, b))
        left, boundary = model(x[:, : b - a], self.attributes, state)
        right, _ = model(x[:, b - a :], self.attributes, boundary)
        runoff = torch.cat([left, right], dim=1)
        if observe is not None:
            observe(runoff)
        q = self.router(runoff, b - a)
        return q, tuple(v.detach() for v in boundary)

    def fit_pass(self, model, optimizer, number):
        start = time.monotonic()
        phase = (1 + math.cos(math.pi * (number - 1) / MILESTONES[-1])) / 2
        rate = RATE * (0.05 + 0.95 * phase)
        for group in optimizer.param_groups:
            group["lr"] = rate
        state = self.initial_state(model)
        model.train()
        self.audit = SignalAudit(self.router.weights)
        losses, norms = [], []
        steps = list(zip(self.windows, self.labels, strict=True))
        for cut, y in tr._progress(steps, f"Pass {number}", "window"):
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(y is not None):
                observe = None if y is None else partial(self.audit.observe, labels=y)
                q, state = self.advance(model, cut, state, observe=observe)
                if y is None:
                    continue
                loss = len(self.windows) * loss_contribution(
                    q, y, self.scale, self.counts
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                losses.append(loss.detach())
                norms.append(norm)
        optimizer.zero_grad(set_to_none=True)
        grad = torch.stack(norms)
        mean = float(torch.stack(losses).sum() / len(self.windows))
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite regional loss")
        return {
            "pass": number,
            "pass_count": number,
            "stage": "regional",
            "rate": rate,
            "updates": len(losses),
            "mean_loss": mean,
            "clipped": int((grad > 1.0).sum()),
            "zero_gradient": int((grad == 0.0).sum()),
            "divides_without_positive_signal": int((self.audit.active == 0).sum()),
            "seconds": time.monotonic() - start,
        }


def train_regional(studies, directory, *, device="cuda", prepare_only=False):
    """Use only source labels, saving at every pass and every frozen evaluation."""
    run = Path(directory)
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(tr.SEED)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(tr.SEED)
        region = RegionalStudy(studies, device=device, response_recipe=recipe())
        region.local.network.dropout.p = DROPOUT
        region.prepare_routing(required=str(region.device))
        ck = _open(run, region)
        print(
            f"{'Preparing' if prepare_only else 'Training'} on {region.device}, "
            f"routing on {region.routing_device}, "
            f"{region.gauges} gauges, {sum(len(s.domain.network) for s in studies)} divides, "
            f"{MILESTONES[-1]} chronological passes",
            flush=True,
        )
        n = len(ck["passes"])
        with tr._recurrent_precision(ck):
            if prepare_only:
                if n:
                    raise ValueError("Hydraulic preparation requires an untrained run")
                _responses(run, region, ck)
                return None
            if n in MILESTONES and ck["epoch"] < MILESTONES.index(n) + 1:
                _evaluate(run, region, ck)
            if n < MILESTONES[-1]:
                panel = Panel(region, _responses(run, region, ck))
                optimizer = torch.optim.Adam(region.local.parameters())
                if n:
                    optimizer.load_state_dict(ck["progress"]["optimizer"])
                for number in range(n + 1, MILESTONES[-1] + 1):
                    print(
                        f"Starting pass {number}/{MILESTONES[-1]} with "
                        f"{len(panel.windows)} chronological windows",
                        flush=True,
                    )
                    row = panel.fit_pass(region.local, optimizer, number)
                    tr._write_csv(
                        run / f"training_signal-{number:03d}.csv",
                        panel.audit.table(studies),
                    )
                    ck["passes"].append(row)
                    ck["progress"] = {
                        **tr._training_state(region, optimizer),
                        "pass": number,
                    }
                    tr._save(run / "latest.pt", ck)
                    tr._write_csv(run / "passes.csv", pd.DataFrame(ck["passes"]))
                    print(
                        f"Pass {number}/{MILESTONES[-1]}, loss {row['mean_loss']:.6g}, "
                        f"{row['updates']} updates, {row['clipped']} clipped, "
                        f"{row['zero_gradient']} zero, "
                        f"{row['divides_without_positive_signal']} divides without "
                        f"positive signal, {row['seconds']:.1f}s",
                        flush=True,
                    )
                    if number in MILESTONES:
                        _evaluate(run, region, ck)
        selected = run / f"epoch-{ck['best_epoch']:03d}" / "config.yml"
        write_review(run, selected, ck)
        return selected
