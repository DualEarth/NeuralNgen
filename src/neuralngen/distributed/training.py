"""A shared OWP LSTM trained through a connected hourly hydraulic simulation."""

from __future__ import annotations

import hashlib
import json
import math
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from neuralngen.utils.performance_measures import nse

from .data import Domain, Study, _hours, new_regional_model
from .owp import OWPLSTM, STATIC_ATTRIBUTES
from .routing import ChannelState, SaintVenant

# Original two-input OWP architecture and Adam schedule, one week per update.
CHUNK_HOURS = 168
EPOCHS = 9
SEED = 101
# Increment with any change that invalidates saved optimizer or hydraulic history.
RECIPE_VERSION = 4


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
    negative_penalty: torch.Tensor


class DistributedLSTM(torch.nn.Module):
    """Each batch contains the exact, ordered upstream closure. No site shuffling."""

    def __init__(self, model: OWPLSTM, domain: Domain):
        super().__init__()
        self.local = model
        self.channel = SaintVenant(domain.network)
        self.register_buffer("attributes", domain.attributes)
        self.register_buffer(
            "area", torch.tensor(domain.network.area_km2, dtype=torch.double)
        )

    def forward(self, forcing, state: StreamState | None = None):
        signed, recurrent = self.local.signed_runoff(
            forcing, self.attributes, None if state is None else state.lstm
        )
        depth = signed.clamp_min(0)
        lateral = depth * (self.area[:, None] / 3.6)
        result = self.channel(
            lateral, None if state is None else state.channel, recompute=self.training
        )
        # The OWP head clips at zero for inference. Retain a training gradient
        # toward zero even if all local predictions in a dry window are negative.
        penalty = (signed.clamp_max(0) / self.local.output_std).square().mean()
        return Simulation(
            depth,
            result.discharge,
            StreamState(recurrent, result.state),
            result.residual,
            penalty,
        )


def _chunks(start, stop):
    for i in range(start, stop, CHUNK_HOURS):
        yield slice(i, min(i + CHUNK_HOURS, stop))


@torch.no_grad()
def _prime(system, domain, stop):
    system.eval()
    state = None
    for window in _chunks(0, stop):
        state = system(domain.forcing[:, window], state).state
    return state


def _fingerprint(study):
    """Identify actual arrays and ordering, independent of input file paths."""
    digest = hashlib.sha256(
        json.dumps(asdict(study.domain.network), sort_keys=True).encode()
    )
    digest.update(
        str(
            (RECIPE_VERSION, CHUNK_HOURS, study.gauges, study.train, study.validation)
        ).encode()
    )
    digest.update(
        study.domain.times[: study.validation.stop]
        .to_numpy(dtype="datetime64[ns]")
        .tobytes()
    )
    for array in (
        study.domain.forcing[:, : study.validation.stop],
        study.domain.attributes,
        study.observed[:, : study.validation.stop],
    ):
        # Truncating the clock makes the 3-D view non-contiguous. Hash one
        # site's bytes at a time, without copying the entire forcing archive.
        for row in array:
            digest.update(memoryview(row.contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def _training_windows(period):
    """Balance the pass so a short tail cannot get its own whole Adam update."""
    size = period.stop - period.start
    count = math.ceil(size / CHUNK_HOURS)
    stops = [period.start + i * size // count for i in range(count + 1)]
    return [slice(a, b) for a, b in zip(stops, stops[1:])]


def _loss_contribution(p, y, scales, counts):
    # Sum over windows recovers the mean of full-record per-gauge losses.
    errors = (p - y).masked_fill(~torch.isfinite(y), 0) / scales
    return (errors.square().sum(1, keepdim=True) / counts).mean()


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


class _Region:
    """Independent routing graphs sharing one LSTM and one optimization clock."""

    def __init__(self, studies):
        self.studies = tuple(studies)
        if not self.studies:
            raise ValueError("Supply at least one training basin")
        self.first = self.studies[0]
        self._validate()
        self.local = new_regional_model(self.studies)
        static = torch.cat([s.domain.attributes for s in self.studies])
        self.attribute_ranges = {
            name: [column.min().item(), column.max().item()]
            for name, column in zip(STATIC_ATTRIBUTES, static.T)
        }
        self.systems = tuple(
            DistributedLSTM(self.local, s.domain) for s in self.studies
        )
        self.gauges = sum(len(s.gauges) for s in self.studies)
        self.divides = sum(len(s.domain.network) for s in self.studies)
        # A changed ordering changes the assignment of dropout draws.
        keys = self.signatures = [_fingerprint(s) for s in self.studies]
        self.signature = (
            keys[0]
            if len(keys) == 1
            else hashlib.sha256("".join(keys).encode("ascii")).hexdigest()
        )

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

    def validation(self, model=None, compiled=False):
        systems = self.systems
        if model is not None:
            # Recreate a missing validation artifact with the selected epoch's
            # backend. Switching to eager can alter the final digits of NSE.
            systems = tuple(DistributedLSTM(model, s.domain) for s in self.studies)
            _prepare_channels(systems, compiled)
        parts = [evaluate(system, s) for system, s in zip(systems, self.studies)]
        if len(parts) == 1:
            return parts[0]
        return Evaluation(*(pd.concat(rows, ignore_index=True) for rows in zip(*parts)))

    def metadata(self):
        parts = []
        for system, study, signature in zip(
            self.systems, self.studies, self.signatures
        ):
            channel = system.channel
            parts.append(
                {
                    "network": asdict(study.domain.network),
                    "case_signature": signature,
                    "training_observations": study.observed[:, study.train]
                    .isfinite()
                    .sum(1)
                    .tolist(),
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
        return parts[0] if len(parts) == 1 else {"basins": parts}


def train_epoch(region, optimizer):
    """Accumulate over basins before each step, retaining only detached states."""
    studies = region.studies
    systems = region.systems
    period = region.first.train
    states = [
        _prime(system, s.domain, period.start) for system, s in zip(systems, studies)
    ]
    for system in systems:
        system.train()
    scales = [s.gauge_scales(region.local.output_std)[:, None] for s in studies]
    counts = [s.observed[:, period].isfinite().sum(1, keepdim=True) for s in studies]
    duration = period.stop - period.start
    losses = []
    worst = 0.0
    windows = _training_windows(period)
    norms = []
    for window in tqdm(windows, desc="Training", unit="window", disable=None):
        optimizer.zero_grad(set_to_none=True)
        has_data = False
        weight = (window.stop - window.start) / duration
        for i, (system, s) in enumerate(zip(systems, studies)):
            y = s.observed[:, window]
            valid = bool(torch.isfinite(y).any())
            with torch.set_grad_enabled(valid):
                output = system(s.domain.forcing[:, window], states[i])
            states[i] = output.state.detach()
            worst = max(worst, output.residual_m3.abs().max().item())
            if not valid:
                continue
            has_data = True
            p = s.gauge_discharge(output.discharge_m3s)
            contribution = _loss_contribution(p, y, scales[i], counts[i])
            # Give every gauge the same full-record weight. Scale the
            # auxiliary runoff penalty by the fraction of all divide-hours.
            gauge_weight = len(s.gauges) / region.gauges
            sites = len(s.domain.network) / region.divides
            loss = len(windows) * (
                contribution * gauge_weight + output.negative_penalty * weight * sites
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite distributed objective")
            loss.backward()
            losses.append(loss.item())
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
    window = getattr(study, period)
    frames = []
    runoff = torch.zeros(len(study.domain.network), dtype=torch.double)
    for chunk, out in simulate(system, study.domain, window):
        runoff += out.local_mm_h.sum(1, dtype=torch.double)
        predicted = study.gauge_discharge(out.discharge_m3s)
        for i, g in enumerate(study.gauges):
            frames.append(
                pd.DataFrame(
                    {
                        "time": study.domain.times[chunk],
                        "location_id": g.location_id,
                        "observed_m3s": study.observed[i, chunk].numpy(),
                        "predicted_m3s": predicted[i].numpy(),
                    }
                )
            )
    series = pd.concat(frames, ignore_index=True)
    return Evaluation(
        gauge_metrics(series), series, _divide_totals(study, window, runoff)
    )


def gauge_metrics(series):
    """Evaluate matching observed hours at each reach or nexus location.

    Positive bias means excess simulated flow. A positive peak lag means a
    later simulated maximum. With missing hours, the peak could fall in a
    gap, so report its timing only for complete records with unique peaks.
    """
    rows = []
    for location, group in series.groupby("location_id"):
        obs = group.observed_m3s.to_numpy(dtype=float)
        pred = group.predicted_m3s.to_numpy(dtype=float)
        valid = np.isfinite(obs)
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"Nonfinite predictions at {location}")
        score = nse(obs, pred)
        y, p = obs[valid], pred[valid]
        # Reversing flows can cancel exactly in physical units, leaving a
        # positive rounding residue. A percentage of that residue is undefined.
        net = y.sum()
        roundoff = np.finfo(float).eps * len(y) * np.abs(y).sum()
        peak_lag = np.nan
        if (
            valid.all()
            and len(y) > 1
            and np.count_nonzero(y == y.max()) == 1
            and np.count_nonzero(p == p.max()) == 1
        ):
            dates = pd.DatetimeIndex(group.time)
            ordered = dates if dates.is_monotonic_increasing else dates.sort_values()
            hour = pd.Timedelta(hours=1)
            if ((ordered[1:] - ordered[:-1]) == hour).all():
                peak_lag = (dates[p.argmax()] - dates[y.argmax()]) / hour
        rows.append(
            {
                "location_id": location,
                "hours": len(obs),
                "valid": int(valid.sum()),
                "nse": score,
                "status": "ok"
                if np.isfinite(score)
                else ("constant" if len(y) else "missing"),
                "rmse_m3s": np.sqrt(np.mean((p - y) ** 2)) if len(y) else np.nan,
                "volume_bias_pct": 100 * (p.sum() - net) / net
                if net > roundoff
                else np.nan,
                "peak_bias_m3s": p.max() - y.max() if len(y) else np.nan,
                "peak_lag_h": peak_lag,
            }
        )
    return pd.DataFrame(rows)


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


def _publish(run, checkpoint, region, validation=None):
    """Rebuild missing derived files from the last committed training state.

    A failed write must never require repeating a committed optimization pass.
    A different bundle at the selected path must never be silently overwritten.
    """
    epoch = checkpoint["best_epoch"]
    if epoch is None:
        return
    folder = run / f"epoch-{epoch:03d}"
    config = folder / "config.yml"
    weights = checkpoint["best_model"]
    if folder.is_symlink():
        raise FileExistsError(
            f"Refusing to publish through a linked model directory {folder}"
        )
    if folder.exists():
        loaded = OWPLSTM.from_owp(config)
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
            raise ValueError(f"Saved best model disagrees with {folder}")
    else:
        loaded = deepcopy(region.local)
        loaded.load_state_dict(weights)
        loaded.export_owp(folder, epoch)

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
    study = region.first
    selection = {
        "epoch": epoch,
        "fit_signature": checkpoint["fingerprint"],
        "training_attribute_ranges": region.attribute_ranges,
        "validation_median_nse": checkpoint["best"],
        "earliest_test_utc": study.domain.times[study.test.start].isoformat() + "Z",
    }
    selection["selection_sha256"] = loaded.selection_digest(selection)
    _write_json(folder / "selection.json", selection)
    _write_csv(run / "history.csv", pd.DataFrame(checkpoint["history"]))
    _write_json(
        run / "best.json",
        {
            "epoch": epoch,
            "config": config.relative_to(run).as_posix(),
            "median_nse": checkpoint["best"],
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


def train(study: Study | Sequence[Study], run_dir, *, epochs=EPOCHS, resume=False):
    """Fit one shared hourly CPU model. Epochs include completed passes."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected positive epochs")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        region = _Region((study,) if isinstance(study, Study) else study)
        return _fit(region, Path(run_dir), epochs, resume)


def _fit(region, run, epochs, resume):
    fingerprint = region.signature
    study = region.first
    optimizer = torch.optim.Adam(region.local.parameters(), lr=0.001)
    latest = run / "latest.pt"
    if not resume and run.exists():
        raise FileExistsError(run)
    if resume:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if ck["fingerprint"] != fingerprint:
            raise ValueError("Training data, recipe or split changed since checkpoint")
        if epochs < ck["epoch"]:
            raise ValueError("Already trained past requested epoch")
        region.local.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        enabled = ck.get("compiled", False)
        ck.setdefault("best_compiled", enabled)
        config = _publish(run, ck, region)
        if epochs == ck["epoch"]:
            return config
        compiled = _prepare_channels(region.systems, enabled)
        ck["compiled"] = compiled[0] if len(compiled) == 1 else compiled
    else:
        # Avoid compiler start-up on short fixtures. Keep this decision
        # independent of the requested total epochs so resume behaves alike.
        compiled = _prepare_channels(
            region.systems, study.train.stop - study.train.start >= 2 * CHUNK_HOURS
        )
        run.mkdir(parents=True, exist_ok=False)
        _write_json(
            run / "study.json",
            {
                **region.metadata(),
                "seed": SEED,
                "compiled_cpu_step": compiled[0] if len(compiled) == 1 else compiled,
                "recipe_version": RECIPE_VERSION,
                "max_window_hours": CHUNK_HOURS,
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
            "epoch": 0,
            "compiled": compiled[0] if len(compiled) == 1 else compiled,
            "model": region.local.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "fingerprint": fingerprint,
            "best": -math.inf,
            "best_epoch": None,
            "best_model": None,
            "history": [],
        }
        _save(latest, ck)
    for epoch in range(ck["epoch"] + 1, epochs + 1):
        t = time.monotonic()
        lr = 0.001 if epoch <= 2 else (0.0008 if epoch <= 4 else 0.0005)
        for group in optimizer.param_groups:
            group["lr"] = lr
        stats = train_epoch(region, optimizer)
        evaluation = region.validation()
        usable = evaluation.metrics[evaluation.metrics.status == "ok"]
        if usable.empty:
            raise ValueError("No variable validation observations for model selection")
        score = float(usable.nse.median())
        stats.update(
            epoch=epoch,
            compiled=all(compiled),
            learning_rate=lr,
            median_nse=score,
            scored_gauges=len(usable),
            seconds=time.monotonic() - t,
        )
        ck["history"].append(stats)
        ck.update(
            epoch=epoch,
            model=region.local.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=torch.get_rng_state(),
        )
        validation = None
        if score > ck["best"]:
            ck.update(
                best=score,
                best_epoch=epoch,
                best_model=deepcopy(ck["model"]),
                best_compiled=ck["compiled"],
            )
            validation = evaluation
        _save(latest, ck)
        config = _publish(run, ck, region, validation)
        print(json.dumps(stats), flush=True)
    return config
