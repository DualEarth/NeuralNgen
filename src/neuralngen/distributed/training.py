"""A shared OWP LSTM trained through a connected hourly hydraulic simulation."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .data import GAUGE_OFFSET_MM_H, Domain, Study, _hours, new_regional_model
from .diagnostics import (
    SKILL_SELECTION,
    EpochEvaluation,
    FittingReplay,
    apply_scales,
    gauge_metrics,
)
from .optimization import initialize_runoff, learning_rate
from .optimization import loss_contribution as _loss_contribution
from .owp import OWPLSTM, STATIC_ATTRIBUTES
from .routing import ChannelState, SaintVenant, route_cuda_group

# Original two-input OWP architecture and Adam schedule, one week per update.
CHUNK_HOURS = 168
EPOCHS = 9
SEED = 101
# Increment with any change that invalidates saved optimizer or hydraulic history.
RECIPE_VERSION = 9
# The first two fields of archived data hashes were the v8 recipe and
# window length. Freeze this prefix so stored studies remain verifiable.
_CASE_PREFIX = (8, 168)


class StreamState(NamedTuple):
    lstm: tuple[torch.Tensor, torch.Tensor]
    channel: ChannelState

    def detach(self):
        return StreamState(tuple(v.detach() for v in self.lstm), self.channel.detach())


class Simulation(NamedTuple):
    local_mm_h: torch.Tensor
    discharge_m3s: torch.Tensor
    state: StreamState
    residual_m3: torch.Tensor


class DistributedLSTM(torch.nn.Module):
    """Each batch contains the exact, ordered upstream closure. No site shuffling."""

    def __init__(self, model: OWPLSTM, domain: Domain, *, channel=None):
        super().__init__()
        self.local = model
        self.channel = SaintVenant(domain.network) if channel is None else channel
        self.register_buffer(
            "attributes", domain.attributes.to(model.input_mean.device)
        )
        self.register_buffer(
            "area", torch.tensor(domain.network.area_km2, dtype=torch.double)
        )

    def runoff(self, forcing, state: StreamState | None = None):
        # Stream just this window. Shared gauge weather copies once per hour,
        # with the site axis broadcast again on the LSTM device.
        device = self.attributes.device
        if forcing.device != device:
            if (
                forcing.ndim == 3
                and forcing.stride(0) == 0
                and not forcing.requires_grad
            ):
                forcing = forcing[:1].to(device).expand_as(forcing)
            else:
                forcing = forcing.to(device)
        depth, recurrent = self.local(
            forcing, self.attributes, None if state is None else state.lstm
        )
        # The routing interface uses host tensors for the independent
        # balance audit. Autograd follows the copies in both directions.
        depth = depth.cpu()
        lateral = depth * (self.area[:, None] / 3.6)
        return depth, recurrent, lateral

    def forward(self, forcing, state: StreamState | None = None):
        depth, recurrent, lateral = self.runoff(forcing, state)
        result = self.channel(
            lateral, None if state is None else state.channel, recompute=self.training
        )
        return Simulation(
            depth,
            result.discharge,
            StreamState(recurrent, result.state),
            result.residual,
        )


def _chunks(start, stop):
    for i in range(start, stop, CHUNK_HOURS):
        yield slice(i, min(i + CHUNK_HOURS, stop))


def _progress(items, phase, unit):
    """Keep interactive bars and periodically report long redirected runs."""
    with tqdm(items, desc=phase, unit=unit, disable=None) as bar:
        if not bar.disable:
            yield from bar
            return
        start = last = time.monotonic()
        for i, item in enumerate(items, 1):
            yield item
            now = time.monotonic()
            if now - last >= 300:
                print(
                    f"{phase} completed {i}/{len(items)} {unit}s "
                    f"in {(now - start) / 60:.1f} min",
                    flush=True,
                )
                last = now


def _groups(systems, *, frozen=False):
    """Fit hydraulic tapes in memory while keeping independent clocks in order.

    Frozen evaluation stores only hour boundaries, not per-step derivatives.
    A 32,768-cell group uses about 85 MiB for two weekly float64 states per
    cell. Leave the smaller graph limit in place for fitting and small GPUs.
    """
    large = frozen and all(
        s.channel._cuda_mesh is not None
        and s.channel._cuda_mesh.total_memory >= 8 * 1024**3
        for s in systems
    )
    max_cases, max_cells = (48, 32768) if large else (8, 4096)
    start = cells = 0
    for i, system in enumerate(systems):
        n = system.channel.dx.numel()
        if i > start and (
            system.channel._cuda_mesh is None
            or i - start >= max_cases
            or cells + n > max_cells
        ):
            yield slice(start, i)
            start, cells = i, 0
        cells += n
    yield slice(start, len(systems))


def _advance(systems, domains, states, window, observed=None):
    """Keep dropout order fixed and dispatch independent channels together."""
    if len(systems) == 1:
        with torch.set_grad_enabled(observed is not None and observed[0]):
            return [systems[0](domains[0].forcing[:, window], states[0])]

    def runoff(i):
        # Grad mode is thread-local. Training retains the original dropout order.
        with torch.set_grad_enabled(observed is not None and observed[i]):
            return systems[i].runoff(domains[i].forcing[:, window], states[i])

    if (
        observed is None
        and torch.get_num_threads() == 1
        and not torch.is_inference_mode_enabled()
        and hasattr(torch, "get_autocast_dtype")
        and not torch.is_autocast_enabled("cpu")
        and all(
            s.attributes.device.type == d.forcing.device.type == "cpu"
            and not s.training
            and not any(m.training for m in s.local.modules())
            for s, d in zip(systems, domains)
        )
    ):
        # Keep each evaluation batch intact and join in the original basin order.
        with ThreadPoolExecutor(max_workers=min(4, len(systems))) as pool:
            local = list(pool.map(runoff, range(len(systems))))
    else:
        local = [runoff(i) for i in range(len(systems))]
    routed = route_cuda_group(
        [system.channel for system in systems],
        [lateral for _, _, lateral in local],
        [None if state is None else state.channel for state in states],
    )
    return [
        Simulation(depth, r.discharge, StreamState(lstm, r.state), r.residual)
        for (depth, lstm, _), r in zip(local, routed)
    ]


@torch.no_grad()
def _spin_up(systems, domains, stop, replays=None):
    for system in systems:
        system.eval()
    states = [None] * len(systems)
    chunks = _chunks(0, stop)
    if replays is not None and stop > 8760:
        chunks = _progress(list(chunks), "Frozen training replay", "window")
    for window in chunks:
        outputs = _advance(systems, domains, states, window)
        states = [out.state for out in outputs]
        if replays is not None:
            for replay, out in zip(replays, outputs):
                replay.record(window, out)
    return states


def _prime(system, domain, stop):
    return _spin_up([system], [domain], stop)[0]


def _fingerprint(study):
    """Identify actual arrays and ordering, independent of input file paths."""
    digest = hashlib.sha256(
        json.dumps(asdict(study.domain.network), sort_keys=True).encode()
    )
    fields = (*_CASE_PREFIX, study.gauges, study.train, study.validation)
    digest.update(str(fields).encode())
    digest.update(
        study.domain.times[: study.validation.stop]
        .to_numpy(dtype="datetime64[ns]")
        .tobytes()
    )
    # Hash the weather of each divide in network order. A broadcast
    # CAMELS series costs one row scan and has the same fingerprint as a
    # materialized copy, even with test hours excluded from a longer array.
    forcing = study.domain.forcing[:, : study.validation.stop]
    shared = forcing.stride(0) == 0
    for row in forcing[:1] if shared else forcing:
        weather = hashlib.sha256(memoryview(row.contiguous().numpy())).digest()
        digest.update(weather * (len(forcing) if shared else 1))
    for array in (study.domain.attributes, study.observed[:, : study.validation.stop]):
        digest.update(memoryview(array.contiguous().numpy()))
    return digest.hexdigest()


def _training_windows(period):
    """Balance the pass so a short tail cannot get its own whole Adam update."""
    size = period.stop - period.start
    count = math.ceil(size / CHUNK_HOURS)
    stops = [period.start + i * size // count for i in range(count + 1)]
    return [slice(a, b) for a, b in zip(stops, stops[1:])]


def _prepare_channels(systems, enabled):
    """Record the actual solver for each basin, including eager fallback."""
    if isinstance(enabled, bool):
        enabled = [enabled] * len(systems)
    if len(enabled) != len(systems) or any(type(flag) is not bool for flag in enabled):
        raise ValueError("Invalid checkpoint channel compilation flags")
    # Preparing a backend (including during recovery) must not advance dropout.
    with torch.random.fork_rng(devices=[]):
        return [
            flag and system.channel.prepare_training()
            for flag, system in zip(enabled, systems)
        ]


def _fine_tune_parent(config, study):
    """Load a selected local bundle whose fitting predates this validation."""
    model = OWPLSTM.from_owp(config)
    # Inference also accepts legacy and third-party bundles. For transfer,
    # require the local selection record that binds the cutoff to the weights.
    record = model.source_files[0].parent / "selection.json"
    if not model.fit_signature or not model.earliest_test_utc:
        raise ValueError("Fine-tuning requires a local bundle with selection.json")
    metadata = json.loads(record.read_text(encoding="utf8"))
    digest = metadata.pop("selection_sha256", None)
    if (
        metadata.get("fit_signature") != model.fit_signature
        or metadata.get("earliest_test_utc") != model.earliest_test_utc
        or model.selection_digest(metadata) != digest
    ):
        raise ValueError("Fine-tuning requires a verified selection.json checksum")
    cutoff = model.earliest_test_utc
    earliest = _hours([cutoff])[0]
    if pd.Timestamp(cutoff).tzinfo is None:
        raise ValueError(f"Invalid fine-tuning parent cutoff {cutoff!r}")
    if study.domain.times[study.validation.start] < earliest:
        raise ValueError(
            f"Validation overlaps parent fitting or selection. Earliest validation hour is {earliest} UTC"
        )
    parent = {
        "source_selection_sha256": digest,
        "source_fit_signature": model.fit_signature,
        "source_epoch": metadata["epoch"],
        "source_earliest_test_utc": cutoff,
        "learning_rate_factor": 0.1,
    }
    # The imported scaler buffers stay fixed. The new run owns its weights,
    # cutoff and selection metadata, with no link back to mutable source files.
    model.fit_signature = model.earliest_test_utc = None
    model.source_files = ()
    model.source_epoch = None
    return model, parent, metadata.get("training_attribute_ranges")


class _Region:
    """Independent routing graphs sharing one LSTM and one optimization clock."""

    def __init__(
        self,
        studies,
        device="cpu",
        *,
        fine_tune=None,
        pooled_depth_after=None,
        pretrain=False,
        response_recipe=None,
    ):
        self.studies = tuple(studies)
        if not self.studies:
            raise ValueError("Supply at least one training basin")
        if fine_tune is not None and len(self.studies) != 1:
            raise ValueError("Fine-tuning requires one study with its gauges")
        if pooled_depth_after is not None and (
            type(pooled_depth_after) is not int
            or pooled_depth_after < 1
            or len(self.studies) < 2
        ):
            raise ValueError(
                "Pooled depth transition requires multiple networks and a positive epoch"
            )
        if type(pretrain) is not bool or (
            pretrain and (fine_tune is not None or pooled_depth_after is not None)
        ):
            raise ValueError(
                "Runoff initialization requires a fresh fit without a scale transition"
            )
        self.pretrain = pretrain
        self.pooled_depth_after = pooled_depth_after
        self.first = self.studies[0]
        self._validate()
        self.fine_tune = None
        if fine_tune is None:
            self.local = new_regional_model(self.studies).to(device)
        else:
            model, self.fine_tune, self.parent_ranges = _fine_tune_parent(
                fine_tune, self.first
            )
            self.local = model.to(device)
        self.device = self.local.input_mean.device
        self.routing_device = "cpu"
        static = torch.cat([s.domain.attributes for s in self.studies])
        self.attribute_ranges = {
            name: [column.min().item(), column.max().item()]
            for name, column in zip(STATIC_ATTRIBUTES, static.T)
        }
        self._proposal_factor = (response_recipe or {}).get("proposal_factor", 1.0)
        self.systems = self._systems(self.local)
        self.gauges = sum(len(s.gauges) for s in self.studies)
        # Freeze the gauge weights once. Validation must never estimate a new
        # denominator from the year being scored.
        offset = (response_recipe or {}).get("training_offset_mm_h", GAUGE_OFFSET_MM_H)
        self.scales = tuple(s.gauge_scales(offset_mm_h=offset) for s in self.studies)
        self.counts = tuple(
            s.observed[:, s.train].isfinite().sum(1, keepdim=True) for s in self.studies
        )
        # A changed ordering changes the assignment of dropout draws.
        keys = self.signatures = [_fingerprint(s) for s in self.studies]
        self.input_signature = (
            keys[0]
            if len(keys) == 1
            else hashlib.sha256("".join(keys).encode("ascii")).hexdigest()
        )
        # The ordered inputs and the optimization recipe must both match
        # for restart. A portable parent is identified by its contents.
        self.recipe = {
            "recipe_version": RECIPE_VERSION,
            "max_window_hours": CHUNK_HOURS,
            "gauge_offset_mm_h": offset,
            "seed": SEED,
        }
        if self.fine_tune is not None:
            self.recipe["fine_tune"] = self.fine_tune
        if self.pooled_depth_after is not None:
            self.recipe["pooled_depth_after"] = self.pooled_depth_after
        if self.pretrain:
            self.recipe["runoff_initialization"] = {
                "epochs": EPOCHS,
                "objective": "signed_upstream_mean_depth_mse",
                "routed_learning_rate_factor": 0.1,
                "routed_training_scale": "pooled_depth",
            }
        if response_recipe is not None:
            if pretrain or self.fine_tune is not None or pooled_depth_after is not None:
                raise ValueError("Response fitting uses its own initialization")
            self.recipe["response_fit"] = response_recipe
        recipe = json.dumps(self.recipe, sort_keys=True, allow_nan=False)
        self.signature = hashlib.sha256(
            (self.input_signature + recipe).encode("utf8")
        ).hexdigest()

    def _systems(self, model):
        return tuple(
            DistributedLSTM(
                model,
                s.domain,
                channel=SaintVenant(
                    s.domain.network, proposal_factor=self._proposal_factor
                ),
            )
            for s in self.studies
        )

    def pooled_scales(self):
        """Convert one standard deviation of regional training depth to gauge flows."""
        std = self.local.output_std.cpu()
        return tuple(s._gauge_areas() * std / 3.6 for s in self.studies)

    def prepare_routing(self, required=None):
        """Keep every basin on the same hydraulic backend across a restart."""
        if required not in (None, "cpu", str(self.device)):
            raise ValueError("Resume requires the original hydraulic device")
        if self.device.type != "cuda" or required == "cpu":
            return
        try:
            for system in self.systems:
                system.channel.prepare_cuda(self.device)
        except (ImportError, OSError, RuntimeError, AssertionError) as exc:
            if required is not None:
                raise RuntimeError("Cannot restore the saved CUDA router") from exc
            for system in self.systems:
                system.channel._cuda_mesh = None
            logging.getLogger(__name__).warning(
                "CUDA routing preflight failed (%s). Routing on CPU.", exc
            )
            return
        self.routing_device = str(self.device)

    def _validate(self):
        reference = self.first
        clock = reference.domain.times[: reference.validation.stop]
        seen = set()
        variable = False
        for s in self.studies:
            # CSV and NetCDF may store equal instants at different resolutions.
            other = s.domain.times[: s.validation.stop]
            if (
                s.train != reference.train
                or s.validation != reference.validation
                or len(other) != len(clock)
                or (other != clock).any()
            ):
                raise ValueError(
                    "Regional cases must share a UTC training and validation clock including warm-up"
                )
            net = s.domain.network
            ids = set(net.divide_ids) | set(net.reach_ids) | set(net.nexus_ids)
            ids.update(g.location_id for g in s.gauges)
            if s.camels_source and s.camels_source.get("gauge_id"):
                ids.add(s.camels_source["gauge_id"])
            overlap = seen.intersection(ids)
            if overlap:
                raise ValueError(
                    f"Overlapping basin cases at {min(overlap)}. Combine nested gauges in one case"
                )
            seen.update(ids)
            valid = s.observed[:, s.validation]
            variable |= any(torch.unique(y[y.isfinite()]).numel() >= 2 for y in valid)
        if not variable:
            raise ValueError("No variable validation observations for model selection")

    def validation(self, model=None, compiled=False, *, fitting_replays=None):
        systems = self.systems
        if self.device.type == "cuda" and (
            model is None or self.routing_device != "cpu"
        ):
            # Select epochs with the same CPU LSTM used by test and BMI. Reuse
            # each compiled channel without moving optimizer-owned parameters.
            inference = deepcopy(self.local).cpu() if model is None else model
            systems = tuple(
                DistributedLSTM(inference, s.domain, channel=system.channel)
                for s, system in zip(self.studies, systems)
            )
        elif model is not None:
            # Recreate a missing validation artifact with the selected epoch's
            # backend. Switching to eager can alter the final digits of NSE.
            systems = self._systems(model)
            _prepare_channels(systems, compiled)
        parts = []
        fitting = []
        zero_divide_hours = zero_network_hours = 0
        for group in _progress(
            list(_groups(systems, frozen=True)), "Validation", "group"
        ):
            studies = self.studies[group]
            replays = (
                [FittingReplay(s) for s in studies]
                if fitting_replays is None
                else fitting_replays[group]
            )
            results = _evaluate_group(
                systems[group], studies, self.first.validation, replays=replays
            )
            for part, replay, scales in zip(results, replays, self.scales[group]):
                fit = replay.metrics()
                apply_scales(fit, replay.study.gauges, scales)
                apply_scales(part.metrics, replay.study.gauges, scales)
                parts.append(part)
                fitting.append(fit)
                zero_divide_hours += replay.zero_divide_hours
                zero_network_hours += replay.zero_network_hours
        return EpochEvaluation(
            *(pd.concat(rows, ignore_index=True) for rows in zip(*parts)),
            pd.concat(fitting, ignore_index=True),
            zero_divide_hours,
            zero_network_hours,
        )

    def metadata(self):
        parts = []
        for system, study, signature, scales, counts in zip(
            self.systems, self.studies, self.signatures, self.scales, self.counts
        ):
            channel = system.channel
            parts.append(
                {
                    "network": asdict(study.domain.network),
                    "case_signature": signature,
                    **(
                        {"camels_hourly": study.camels_source}
                        if study.camels_source
                        else {}
                    ),
                    "gauge_scales_m3s": scales.tolist(),
                    "training_observations": counts.flatten().tolist(),
                    "validation_observations": study.observed[:, study.validation]
                    .isfinite()
                    .sum(1)
                    .tolist(),
                    "gauges": [asdict(g) for g in study.gauges],
                    "first_downstream_gauges": study.first_downstream_gauges(),
                    "channel_cells": channel.dx.numel(),
                    "section": "compound" if channel.compound else "rectangular",
                    "max_cell_length_m": channel.dx.max().item(),
                    "courant": channel.courant,
                }
            )
        if self.pooled_depth_after is not None or self.pretrain:
            for part, scale in zip(parts, self.pooled_scales()):
                part["pooled_scales_m3s"] = scale.tolist()
        return parts[0] if len(parts) == 1 else {"basins": parts}


def train_epoch(region, optimizer, *, pooled_depth=False):
    """Accumulate over basins before each step, retaining only detached states."""
    studies = region.studies
    systems = region.systems
    # Keep the validation normalization fixed throughout the experiment.
    scales = region.pooled_scales() if pooled_depth else region.scales
    period = region.first.train
    domains = [s.domain for s in studies]
    groups = list(_groups(systems))
    states = []
    for group in groups:
        states.extend(_spin_up(systems[group], domains[group], period.start))
    for system in systems:
        system.train()
    losses = []
    worst = 0.0
    windows = _training_windows(period)
    norms = []
    dry_windows = 0
    for window in _progress(windows, "Training", "window"):
        optimizer.zero_grad(set_to_none=True)
        has_data = False
        for group in groups:
            basins = studies[group]
            targets = [s.observed[:, window] for s in basins]
            valid = [bool(torch.isfinite(y).any()) for y in targets]
            outputs = _advance(
                systems[group], domains[group], states[group], window, valid
            )
            regional_losses = []
            for i, (s, y, active, output) in enumerate(
                zip(basins, targets, valid, outputs), group.start
            ):
                states[i] = output.state.detach()
                worst = max(worst, output.residual_m3.abs().max().item())
                if not active:
                    continue
                dry_windows += int(not output.local_mm_h.detach().any())
                p = s.gauge_discharge(output.discharge_m3s)
                contribution = _loss_contribution(
                    p, y, scales[i][:, None], region.counts[i]
                )
                # Each gauge has the same weight over the full training record.
                loss = len(windows) * contribution * (len(s.gauges) / region.gauges)
                regional_losses.append(loss)
            if regional_losses:
                loss = sum(regional_losses)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite distributed objective")
                loss.backward()
                losses.append(loss.item())
                has_data = True
        if not has_data:
            continue
        norm = torch.nn.utils.clip_grad_norm_(
            region.local.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        norms.append(norm.item())
    if not losses:
        raise ValueError("No observed training hours")
    return {
        "updates": len(norms),
        "mean_loss": float(sum(losses) / len(windows)),
        "grad_norm_max": max(norms),
        "clipped_updates": sum(n > 1 for n in norms),
        "zero_gradient_updates": norms.count(0.0),
        "zero_runoff_basin_windows": dry_windows,
        "max_abs_balance_m3": worst,
    }


@torch.no_grad()
def simulate(system, domain, window):
    """Use historic meteorology only to establish the states for this split."""
    state = _prime(system, domain, window.start)
    for chunk in _chunks(window.start, window.stop):
        output = system(domain.forcing[:, chunk], state)
        state = output.state
        yield chunk, output


class Evaluation(NamedTuple):
    metrics: pd.DataFrame
    series: pd.DataFrame
    divides: pd.DataFrame


def _divide_totals(study, window, runoff):
    """Report local water quantities independently of gauge data availability."""
    domain = study.domain
    net = domain.network
    rain = domain.forcing[:, window, 0].sum(1, dtype=torch.double).numpy()
    mm = runoff.numpy()
    return pd.DataFrame(
        {
            "divide_id": net.divide_ids,
            "reach_id": net.reach_ids,
            "first_downstream_gauge": study.first_downstream_gauges(),
            "hours": window.stop - window.start,
            "area_km2": net.area_km2,
            **dict(zip(STATIC_ATTRIBUTES, domain.attributes.T.numpy())),
            "precipitation_mm": rain,
            "local_runoff_mm": mm,
            "local_runoff_m3": mm * np.asarray(net.area_km2) * 1000,
            "runoff_ratio": np.divide(
                mm, rain, out=np.full_like(mm, np.nan), where=rain > 0
            ),
        }
    )


@torch.no_grad()
def evaluate(system, study, period="validation") -> Evaluation:
    if period not in ("validation", "test"):
        raise ValueError("Choose validation or test")
    if period == "test" and system.local.earliest_test_utc is not None:
        _check_test_start(study, system.local.earliest_test_utc)
    return _evaluate_group([system], [study], getattr(study, period))[0]


@torch.no_grad()
def _evaluate_group(systems, studies, window, *, replays=None):
    domains = [s.domain for s in studies]
    states = _spin_up(systems, domains, window.start, replays)
    frames = [[] for _ in studies]
    runoff = [torch.zeros(len(d.network), dtype=torch.double) for d in domains]
    for chunk in _chunks(window.start, window.stop):
        outputs = _advance(systems, domains, states, chunk)
        for i, (study, out) in enumerate(zip(studies, outputs)):
            states[i] = out.state
            if replays is not None:
                replays[i].record(chunk, out)
            runoff[i] += out.local_mm_h.sum(1, dtype=torch.double)
            predicted = study.gauge_discharge(out.discharge_m3s)
            for g, gauge in enumerate(study.gauges):
                frames[i].append(
                    pd.DataFrame(
                        {
                            "time": study.domain.times[chunk],
                            "location_id": gauge.location_id,
                            "observed_m3s": study.observed[g, chunk].numpy(),
                            "predicted_m3s": predicted[g].numpy(),
                        }
                    )
                )
    results = []
    for study, rows, total in zip(studies, frames, runoff):
        series = pd.concat(rows, ignore_index=True)
        results.append(
            Evaluation(
                gauge_metrics(series), series, _divide_totals(study, window, total)
            )
        )
    return results


def _write_file(path, writer):
    """Keep the previous complete file visible until its replacement is ready."""
    # A previous attempt's staging path might belong to another file or link.
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        writer(pending)
        pending.replace(path)


def _write_json(path, values):
    text = json.dumps(values, indent=2, allow_nan=False) + "\n"
    _write_file(path, lambda dest: dest.write_text(text, encoding="utf8"))


def _write_csv(path, frame):
    _write_file(path, lambda dest: frame.to_csv(dest, index=False))


def _save(path, checkpoint):
    _write_file(path, lambda dest: torch.save(checkpoint, dest))


def _skill_record(checkpoint, row):
    if checkpoint.get("selection") != SKILL_SELECTION:
        return {}
    return {
        "selection": SKILL_SELECTION,
        "passed_gauges": row["passed_gauges"],
        "median_abs_bias_pct": row["median_abs_bias_pct"],
    }


def _export_epoch(run, checkpoint, region, epoch, weights):
    """Bind one compact OWP bundle to its score and training identity."""
    folder = run / f"epoch-{epoch:03d}"
    # OWP requires a positive epoch in its model file and config. The
    # unchanged parent keeps that number inside the epoch-000 directory.
    bundle_epoch = epoch if epoch else region.fine_tune["source_epoch"]
    config = folder / "config.yml"
    if folder.is_symlink():
        raise FileExistsError(
            f"Refusing to publish through a linked model directory {folder}"
        )
    if folder.exists():
        loaded = OWPLSTM.from_owp(config)
        if loaded.source_epoch != bundle_epoch:
            raise ValueError(f"Saved epoch disagrees with {folder}")
        # The same training observations can yield identical weights for
        # experiments with different held-out observations and scores.
        if (
            loaded.fit_signature is not None
            and loaded.fit_signature != region.signature
        ):
            raise ValueError(
                f"Saved selection disagrees with this experiment in {folder}"
            )
        if any(not torch.equal(v, weights[k]) for k, v in loaded.state_dict().items()):
            raise ValueError(f"Saved model disagrees with {folder}")
    else:
        loaded = deepcopy(region.local).cpu()
        loaded.load_state_dict(weights)
        loaded.export_owp(folder, bundle_epoch)

    study = region.first
    row = next(row for row in checkpoint["history"] if row["epoch"] == epoch)
    selection = {
        "epoch": bundle_epoch,
        "fit_signature": checkpoint["fingerprint"],
        **_skill_record(checkpoint, row),
        "training_attribute_ranges": region.attribute_ranges,
        "validation_median_nse": row["median_nse"],
        "validation_loss": row["validation_loss"],
        "earliest_test_utc": study.domain.times[study.test.start].isoformat() + "Z",
    }
    if region.fine_tune is not None:
        selection.update(fine_tune=region.fine_tune, fine_tune_epoch=epoch)
        if epoch == 0:
            # The baseline has never trained on the target terrain. Preserve
            # extrapolation warnings even when its validation score wins.
            selection["training_attribute_ranges"] = region.parent_ranges
    selection["selection_sha256"] = loaded.selection_digest(selection)
    _write_json(folder / "selection.json", selection)
    return config, loaded


def _publish(run, checkpoint, region, validation=None):
    """Publish after committing latest.pt, including recovery after interruption.

    Every epoch retains its inference bundle. Only validation improvements
    write hourly predictions. The best pointer is always published last.
    """
    epoch = checkpoint["best_epoch"]
    if epoch is None:
        return
    current = checkpoint["epoch"]
    if current != epoch:
        _export_epoch(run, checkpoint, region, current, checkpoint["model"])
    config, loaded = _export_epoch(
        run, checkpoint, region, epoch, checkpoint["best_model"]
    )
    folder = config.parent
    metrics = folder / "validation_metrics.csv"
    series = folder / "validation_predictions.csv"
    divides = folder / "validation_divides.csv"
    if validation is None and (
        loaded.fit_signature is None
        or not all(file.is_file() for file in (metrics, series, divides))
    ):
        validation = region.validation(loaded, checkpoint["best_compiled"])
    if validation is not None:
        _write_csv(metrics, validation.metrics)
        _write_csv(series, validation.series)
        _write_csv(divides, validation.divides)
    best_row = next(row for row in checkpoint["history"] if row["epoch"] == epoch)
    _write_csv(run / "history.csv", pd.DataFrame(checkpoint["history"]))
    for key in ("validation_history", "fitting_history"):
        if checkpoint.get(key):
            _write_csv(run / f"{key}.csv", pd.DataFrame(checkpoint[key]))
    _write_json(
        run / "best.json",
        {
            "epoch": epoch,
            "config": config.relative_to(run).as_posix(),
            "median_nse": best_row["median_nse"],
            **_skill_record(checkpoint, best_row),
            "validation_loss": checkpoint["best_loss"],
        },
    )
    return config


def check_test_period(study: Study, config):
    """Detect overlap with local training/selection. Allow later spatial transfer."""
    record = Path(config).parent / "selection.json"
    if not record.exists():
        return False
    metadata = json.loads(record.read_text(encoding="utf8"))
    _check_test_start(study, metadata.get("earliest_test_utc"))
    return True


def _check_test_start(study, cutoff):
    earliest = _hours([cutoff])[0]
    if pd.Timestamp(cutoff).tzinfo is None:
        raise ValueError(f"Invalid test cutoff {cutoff!r}")
    if study.domain.times[study.test.start] < earliest:
        raise ValueError(
            f"Test overlaps training or validation. Earliest test hour is {earliest} UTC"
        )


def train(
    study: Study | Sequence[Study],
    run_dir,
    *,
    epochs=EPOCHS,
    resume=False,
    device="cpu",
    fine_tune=None,
    pooled_depth_after=None,
    pretrain=False,
):
    """Fit a shared model, optionally adapting a selected local OWP config.

    Re-supply the same parent when resuming a fine-tune. Its frozen validation
    score is eligible for selection as epoch zero before any Adam updates.
    The coastal experiment can use a common residual depth scale after a
    specified epoch. The OWP pilot initializes local runoff with fitting
    labels and then uses a fresh optimizer for the routed epochs. Selection
    always uses frozen routed predictions and gauge-specific scales.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected positive epochs")
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        if index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device {device}")
        devices = [index]
    elif device.type != "cpu":
        raise ValueError("Choose a CPU or CUDA device for LSTM training")
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(SEED)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(SEED)
        region = _Region(
            (study,) if isinstance(study, Study) else study,
            device,
            fine_tune=fine_tune,
            pooled_depth_after=pooled_depth_after,
            pretrain=pretrain,
        )
        return _fit(region, Path(run_dir), epochs, resume)


def _training_state(region, optimizer):
    """Keep OWP tensors on CPU in checkpoints and preserve the dropout stream."""
    state = {
        "model": {k: v.cpu() for k, v in region.local.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "device": str(region.device),
        "routing_device": region.routing_device,
    }
    if region.device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(region.device)
    return state


@contextmanager
def _recurrent_precision(checkpoint):
    """Use full FP32 for new GPU fits and preserve the caller's backend policy.

    Earlier checkpoints inherited their process settings. Keep that behavior on
    restart instead of changing the arithmetic midway through a fit.
    """
    mode = checkpoint.get("cudnn_rnn_precision")
    if mode is None:
        yield
        return
    if mode != "ieee":
        raise ValueError("Unsupported recurrent precision in training checkpoint")
    backend = torch.backends.cudnn
    if hasattr(backend, "rnn") and hasattr(backend.rnn, "fp32_precision"):
        obj, flag, value = backend.rnn, "fp32_precision", mode
    else:  # PyTorch versions predating operator-specific precision settings.
        obj, flag, value = backend, "allow_tf32", False
    previous = getattr(obj, flag)
    try:
        setattr(obj, flag, value)
        yield
    finally:
        setattr(obj, flag, previous)


def _fit(region, run, epochs, resume):
    fingerprint = region.signature
    study = region.first
    factor = region.fine_tune["learning_rate_factor"] if region.fine_tune else 1.0
    if region.pretrain:
        factor = region.recipe["runoff_initialization"]["routed_learning_rate_factor"]
    optimizer = torch.optim.Adam(region.local.parameters(), lr=0.001 * factor)
    latest = run / "latest.pt"
    if not resume and run.exists():
        raise FileExistsError(run)
    if resume:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if ck["fingerprint"] != fingerprint:
            raise ValueError("Training data, recipe or split changed since checkpoint")
        # Check provenance before restoring RNG or publishing any files.
        study_file = run / "study.json"
        if not study_file.is_file():
            raise ValueError("Missing study.json for the training checkpoint")
        metadata = json.loads(study_file.read_text(encoding="utf8"))
        if (
            not isinstance(metadata, dict)
            or metadata.get("fingerprint") != fingerprint
            or any(metadata.get(k) != v for k, v in region.recipe.items())
        ):
            raise ValueError("Saved study.json disagrees with the training checkpoint")
        if epochs < ck["epoch"]:
            raise ValueError("Already trained past requested epoch")
        if ck.get("device", "cpu") != str(region.device):
            raise ValueError("Resume requires the original LSTM training device")
        if region.device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], region.device)
        region.local.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        region.prepare_routing(ck.get("routing_device", "cpu"))
        enabled = ck.get("compiled", False)
        ck.setdefault("best_compiled", enabled)
        config = _publish(run, ck, region)
        if epochs == ck["epoch"]:
            return config
        compiled = _prepare_channels(region.systems, enabled)
        ck["compiled"] = compiled[0] if len(compiled) == 1 else compiled
    else:
        region.prepare_routing()
        # Avoid compiler start-up on short fixtures. Keep this decision
        # independent of the requested total epochs so resume behaves alike.
        compiled = _prepare_channels(
            region.systems, study.train.stop - study.train.start >= 2 * CHUNK_HOURS
        )
        precision = (
            {"cudnn_rnn_precision": "ieee"} if region.device.type == "cuda" else {}
        )
        initial = {}
        if region.pretrain:
            # The first committed checkpoint contains the initialized model.
            # A restart uses it directly and never repeats these updates.
            devices = [region.device] if region.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), _recurrent_precision(
                precision
            ):
                initial["initialization_history"] = initialize_runoff(
                    region.local, region.studies, _training_windows(study.train), EPOCHS
                )
        run.mkdir(parents=True, exist_ok=False)
        _write_json(
            run / "study.json",
            {
                **region.metadata(),
                **precision,
                **region.recipe,
                **initial,
                "device": str(region.device),
                "routing_device": region.routing_device,
                "compiled_cpu_step": compiled[0] if len(compiled) == 1 else compiled,
                "objective": "normalized_routed_discharge_mse",
                "selection": "minimum_validation_loss",
                "epoch_exports": "all",
                "head_dropout": region.local.network.dropout.p,
                "hidden_size": region.local.hidden_size,
                "fingerprint": fingerprint,
                "start_utc": str(study.domain.times[0]),
                "train_start": str(study.domain.times[study.train.start]),
                "validation_start": str(study.domain.times[study.validation.start]),
                "test_start": str(study.domain.times[study.test.start]),
                "torch": str(torch.__version__),
                "numpy": str(np.__version__),
                "pandas": str(pd.__version__),
            },
        )
        ck = {
            **precision,
            "epoch": 0,
            "compiled": compiled[0] if len(compiled) == 1 else compiled,
            **_training_state(region, optimizer),
            "fingerprint": fingerprint,
            "best_loss": math.inf,
            "best_epoch": None,
            "best_model": None,
            "history": [],
        }
        _save(latest, ck)
    print(
        f"Training on {region.device}, routing on {region.routing_device}, "
        f"{region.gauges} gauges, residual-only loss",
        flush=True,
    )
    # A restart from the initial checkpoint must still evaluate the parent.
    first = ck["epoch"] + 1
    if region.fine_tune is not None and ck["best_epoch"] is None:
        first = 0
    for epoch in range(first, epochs + 1):
        print(f"Starting epoch {epoch}/{epochs}", flush=True)
        t = time.monotonic()
        if epoch == 0:
            lr = 0.0
            stats = {
                "updates": 0,
                "mean_loss": None,
                "grad_norm_max": None,
                "clipped_updates": 0,
                "zero_gradient_updates": 0,
                "zero_runoff_basin_windows": 0,
                "max_abs_balance_m3": None,
            }
        else:
            lr = factor * learning_rate(epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            with _recurrent_precision(ck):
                switch = region.pooled_depth_after
                pooled = region.pretrain or (switch is not None and epoch > switch)
                stats = train_epoch(region, optimizer, pooled_depth=pooled)
                if region.pretrain or switch is not None:
                    stats["training_scale"] = "pooled_depth" if pooled else "gauge"
        end_train = time.monotonic()
        if end_train - t >= 300:
            print(f"Epoch {epoch}/{epochs} replaying with frozen weights", flush=True)
        evaluation = region.validation()
        elapsed = time.monotonic() - end_train
        stats.update(
            **evaluation.summary(len(region.studies)),
            training_seconds=end_train - t,
            validation_seconds=elapsed,
            epoch=epoch,
            compiled=all(compiled),
            routing_device=region.routing_device,
            learning_rate=lr,
            seconds=time.monotonic() - t,
        )
        ck["history"].append(stats)
        # Keep gauge-level scores even when validation did not improve.
        for key, metrics in (
            ("fitting_history", evaluation.fitting),
            ("validation_history", evaluation.metrics),
        ):
            ck.setdefault(key, []).extend(
                {"epoch": epoch, **row} for row in metrics.to_dict("records")
            )
        ck.update(epoch=epoch, **_training_state(region, optimizer))
        validation = None
        validation_loss = stats["validation_loss"]
        if validation_loss < ck["best_loss"]:
            ck.update(
                best_loss=validation_loss,
                best_epoch=epoch,
                best_model=deepcopy(ck["model"]),
                best_compiled=ck["compiled"],
            )
            validation = evaluation
        _save(latest, ck)
        config = _publish(run, ck, region, validation)
        print(json.dumps(stats), flush=True)
    return config
