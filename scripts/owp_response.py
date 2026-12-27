"""Regional checkpointing and the original two-stage runoff schedule."""

import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import response_fit as fit
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.__main__ import _publish as publish_directory
from neuralngen.distributed.diagnostics import (
    SKILL_SELECTION,
    FittingReplay,
    check_regional_backend,
    validation_rank,
)
from neuralngen.distributed.optimization import upstream_weights


def recipe():
    """This schedule is independent of the historical routed epoch budget."""
    return {
        "version": 1,
        "runoff_passes": fit.PASSES,
        "refinement_passes": fit.REFINEMENT,
        "evaluation_passes": list(fit.MILESTONES),
        "taps": fit.TAPS,
        "context_hours": fit.CONTEXT,
        "runoff_scale": "pooled_depth",
        "refinement_offset_mm_h": 0.01,
        "peak_rates": [0.002, 0.0002],
        "schedule": "cosine_to_five_percent",
        "clip_norm": 1.0,
    }


def completed_evaluations(run, metadata, legacy_epochs):
    """Accept the response schedule only after all planned passes and replays."""
    if "response_fit" not in metadata:
        return legacy_epochs
    spec = metadata["response_fit"]
    if spec.get("version") == 2:
        from owp_regional import recipe as regional_recipe

        expected = regional_recipe()
    else:
        expected = recipe()
    if spec != expected or (
        spec.get("selection") is not None
        and metadata.get("selection") != spec["selection"]
    ):
        raise ValueError("Unknown response schedule")
    history = pd.read_csv(run / "history.csv")
    if history.pass_count.tolist() != expected["evaluation_passes"]:
        raise ValueError("Incomplete response fitting record")
    return len(expected["evaluation_passes"])


def _calibrate(replays):
    """Estimate gauge responses from paired simulations before validation starts."""
    kernels, inactive = [], []
    for replay in replays:
        routed = replay.pred * 3.6 / replay.study._gauge_areas()[:, None]
        for gauge, x, q in zip(replay.study.gauges, replay.direct, routed):
            if not torch.isfinite(x).all() or not torch.isfinite(q).all():
                raise FloatingPointError(
                    f"Incomplete calibration at {gauge.location_id}"
                )
            if not x.any() or not q[fit.TAPS - 1 :].any():
                # An inactive gauge supplies no timing information. Preserve
                # its residual and the other gauges' fitted kernels.
                kernel = np.zeros(fit.TAPS)
                kernel[0] = 1.0
                inactive.append(gauge.location_id)
            else:
                kernel = fit.estimate_filters(x[None].numpy(), q[None].numpy())[0]
            kernels.append(kernel)
    if inactive:
        print(
            f"No simulated flow for timing fit, using zero delay at {inactive}",
            flush=True,
        )
    return torch.from_numpy(np.stack(kernels)), inactive


def _write_progress(run, ck, region):
    tr._write_csv(run / "passes.csv", pd.DataFrame(ck["passes"]))
    if "kernels" in ck:
        table = pd.DataFrame(
            ck["kernels"].numpy(), columns=[f"lag_{i}" for i in range(fit.TAPS)]
        )
        locations = [g.location_id for s in region.studies for g in s.gauges]
        table.insert(0, "location_id", locations)
        table.insert(
            0,
            "gauge",
            [
                (s.camels_source or {}).get("gauge_id", g.location_id)
                for s in region.studies
                for g in s.gauges
            ],
        )
        table["inactive"] = table.location_id.isin(ck["inactive"])
        tr._write_csv(run / "travel_time.csv", table)


def _evaluate(run, region, ck):
    number = len(ck["passes"])
    epoch = ck["epoch"] + 1
    milestones = region.recipe["response_fit"]["evaluation_passes"]
    regional = ck.get("selection") == SKILL_SELECTION
    if number != milestones[epoch - 1]:
        raise ValueError("Unexpected response evaluation boundary")
    print(
        f"Frozen hydraulic replay {epoch}/{len(milestones)} after pass {number}",
        flush=True,
    )
    start = time.monotonic()
    replays = None
    if not regional and number == fit.PASSES:
        replays = [
            FittingReplay(s, projection=upstream_weights([s])) for s in region.studies
        ]
    result = region.validation(fitting_replays=replays)
    if replays is not None:
        ck["kernels"], ck["inactive"] = _calibrate(replays)
    rows = ck["passes"][ck["history"][-1]["pass_count"] if ck["history"] else 0 :]
    train_s = sum(row["seconds"] for row in rows)
    score_s = time.monotonic() - start
    stats = {
        "epoch": epoch,
        "pass_count": number,
        "stage": rows[-1]["stage"],
        "updates": sum(row["updates"] for row in rows),
        "mean_loss": rows[-1]["mean_loss"],
        "learning_rate": rows[-1]["rate"],
        "clipped_updates": sum(row["clipped"] for row in rows),
        "training_seconds": train_s,
        "validation_seconds": score_s,
        "seconds": train_s + score_s,
        "routing_device": region.routing_device,
        **result.summary(len(region.studies)),
    }
    if regional:
        from owp_diagnostics import audit_summary

        stats.update(audit_summary(result.divides))
        tr._write_csv(run / f"runoff_audit-{epoch:03d}.csv", result.divides)
        improved = not ck["history"] or validation_rank(stats) < min(
            map(validation_rank, ck["history"])
        )
    else:
        improved = stats["validation_loss"] < ck["best_loss"]
    ck["history"].append(stats)
    for key, metrics in (
        ("fitting_history", result.fitting),
        ("validation_history", result.metrics),
    ):
        ck.setdefault(key, []).extend(
            {"epoch": epoch, "pass_count": number, **row}
            for row in metrics.to_dict("records")
        )
    # 'model' always belongs to a scored replay. A mid-stage restart keeps
    # the optimizer-owned weights in 'progress' until scoring completes.
    ck.update(epoch=epoch, model=deepcopy(ck["progress"]["model"]))
    if improved:
        ck.update(
            best_loss=stats["validation_loss"], best_epoch=epoch, best_model=ck["model"]
        )
    tr._save(run / "latest.pt", ck)
    _write_progress(run, ck, region)
    tr._publish(run, ck, region, result if improved else None)
    print(json.dumps(stats, allow_nan=False), flush=True)


def _open(run, region):
    latest = run / "latest.pt"
    device = str(region.device)
    spec = region.recipe["response_fit"]
    milestones = spec["evaluation_passes"]
    selection = spec.get("selection")
    if latest.is_file():
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        meta = json.loads((run / "study.json").read_text())
        if (
            ck["fingerprint"] != region.signature
            or ck.get("selection") != selection
            or meta.get("selection") != (selection or "minimum_validation_loss")
            or meta.get("fingerprint") != region.signature
            or any(meta.get(k) != v for k, v in region.recipe.items())
        ):
            raise ValueError(
                "Training data, split or response recipe changed since checkpoint"
            )
        if device != ck["device"] or region.routing_device != ck["routing_device"]:
            raise ValueError("Resume requires original training and routing devices")
        if selection == SKILL_SELECTION:
            check_regional_backend(ck, meta)
        n = len(ck["passes"])
        if (
            ck["epoch"] != len(ck["history"])
            or [row["pass_count"] for row in ck["history"]] != milestones[: ck["epoch"]]
            or not sum(x < n for x in milestones)
            <= ck["epoch"]
            <= sum(x <= n for x in milestones)
            or n > milestones[-1]
            or [row["pass_count"] for row in ck["passes"]] != list(range(1, n + 1))
        ):
            raise ValueError("Inconsistent saved response history")
        if selection == SKILL_SELECTION and ck["history"]:
            chosen = min(ck["history"], key=validation_rank)
            if (
                chosen["epoch"] != ck["best_epoch"]
                or chosen["validation_loss"] != ck["best_loss"]
            ):
                raise ValueError("Inconsistent regional selection history")
        tr._publish(run, ck, region)
        if n:
            progress = ck["progress"]
            stage_pass = (
                n if selection is not None or n <= fit.PASSES else n - fit.PASSES
            )
            if progress["pass"] != stage_pass:
                raise ValueError("Inconsistent optimizer pass")
            region.local.load_state_dict(progress["model"])
            torch.set_rng_state(progress["rng"])
            if region.device.type == "cuda":
                torch.cuda.set_rng_state(progress["cuda_rng"], region.device)
            _write_progress(run, ck, region)
        print(f"Resuming after {n} passes and {ck['epoch']} frozen replays", flush=True)
        return ck

    study = region.first
    meta = {
        **region.metadata(),
        **region.recipe,
        "fingerprint": region.signature,
        "device": device,
        "routing_device": region.routing_device,
        "objective": spec.get("objective", "two_stage_runoff_residual_mse"),
        "selection": selection or "minimum_validation_loss",
        "epoch_exports": "all_hydraulic_replays",
        "head_dropout": region.local.network.dropout.p,
        "hidden_size": region.local.hidden_size,
        "start_utc": str(study.domain.times[0]),
        "train_start": str(study.domain.times[study.train.start]),
        "validation_start": str(study.domain.times[study.validation.start]),
        "test_start": str(study.domain.times[study.test.start]),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "cudnn_rnn_precision": "ieee",
    }
    ck = {
        "epoch": 0,
        "fingerprint": region.signature,
        "device": device,
        "routing_device": region.routing_device,
        "best_loss": math.inf,
        "best_epoch": None,
        "best_compiled": False,
        "compiled": False,
        "passes": [],
        "history": [],
        "progress": None,
        "cudnn_rnn_precision": "ieee",
    }
    if selection is not None:
        ck["selection"] = selection
    # Publish the initial metadata and restart point together. A failed
    # allocation or power interruption leaves the target path free for retry.
    with publish_directory(run) as staged:
        tr._write_json(staged / "study.json", meta)
        tr._save(staged / "latest.pt", ck)
    return ck


def train_response(studies, directory, *, device="cuda"):
    """Train the fixed runoff schedule, resuming from the last complete pass."""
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
        region = tr._Region(studies, device=device, response_recipe=recipe())
        region.prepare_routing(required=str(region.device))
        ck = _open(run, region)
        print(
            f"Training on {region.device}, routing on {region.routing_device}, "
            f"{region.gauges} gauges, {sum(len(s.domain.network) for s in studies)} divides, "
            f"{fit.PASSES} runoff + {fit.REFINEMENT} refinement passes",
            flush=True,
        )
        # A process can stop between committing a pass and its full replay.
        if (
            ck["epoch"] < len(fit.MILESTONES)
            and len(ck["passes"]) == fit.MILESTONES[ck["epoch"]]
        ):
            _evaluate(run, region, ck)

        def commit(row, optimizer, order):
            n = len(ck["passes"]) + 1
            stage = "runoff" if n <= fit.PASSES else "refinement"
            ck["passes"].append(dict(row, pass_count=n, stage=stage))
            ck["progress"] = {
                **tr._training_state(region, optimizer),
                "pass": row["pass"],
                "order": order.get_state(),
            }
            tr._save(run / "latest.pt", ck)
            tr._write_csv(run / "passes.csv", pd.DataFrame(ck["passes"]))
            print(
                f"Pass {n}/{fit.MILESTONES[-1]} {stage}, loss {row['mean_loss']:.6g}, "
                f"{row['updates']} updates, {row['clipped']} clipped, {row['seconds']:.1f}s",
                flush=True,
            )
            if n in fit.MILESTONES:
                _evaluate(run, region, ck)

        with tr._recurrent_precision(ck):
            if len(ck["passes"]) < fit.PASSES:
                fit._fit(
                    region.local,
                    region.studies,
                    tr.SEED,
                    checkpoint=ck["progress"],
                    on_pass=commit,
                )
            n = len(ck["passes"])
            if n < fit.MILESTONES[-1]:
                fit._fit(
                    region.local,
                    region.studies,
                    tr.SEED,
                    ck["kernels"].numpy(),
                    checkpoint=ck["progress"] if n > fit.PASSES else None,
                    on_pass=commit,
                )
        return run / f"epoch-{ck['best_epoch']:03d}" / "config.yml"
