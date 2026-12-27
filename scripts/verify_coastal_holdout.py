"""Score one unseen NGIAB basin with a frozen regional OWP export.

The 2018-2022 and 2022-2023 scores measure spatial transfer during the
source training and validation years. The October 2023 to May 2024 score
also holds out time. September 2018 supplies 720 hours of spin-up.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.__main__ import _check_attributes, _publish
from neuralngen.distributed.data import load_study
from neuralngen.distributed.diagnostics import (
    SKILL_SELECTION,
    check_regional_backend,
    validation_rank,
    validation_skill,
)
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import (
    DistributedLSTM,
    check_test_period,
    gauge_metrics,
    simulate,
)

CLOCK = pd.to_datetime(
    ["2018-09-01", "2018-10-01", "2022-10-01", "2023-10-01", "2024-06-01"]
)
PHASES = ("train", "validation", "test")
IDENTITIES = ("divide_ids", "reach_ids", "nexus_ids")
HOUR = pd.Timedelta(hours=1)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source(run):
    """Require a selected bundle linked to the training basin inventory."""
    source = _json(run / "study.json")
    best = _json(run / "best.json")
    if "fine_tune" in source:
        raise ValueError("Parent training basins are unknown for a fine-tuned model")
    if best["config"] != f"epoch-{best['epoch']:03d}/config.yml":
        raise ValueError("Selected configuration and epoch disagree")
    config = run / best["config"]
    selection = _json(config.parent / "selection.json")
    model = OWPLSTM.from_owp(config).requires_grad_(False)
    if (
        not selection.get("selection_sha256")
        or selection["epoch"] != best["epoch"]
        or selection.get("validation_median_nse") != best.get("median_nse")
        or selection.get("validation_loss") != best.get("validation_loss")
        or not model.fit_signature
        or model.fit_signature != source["fingerprint"]
    ):
        raise ValueError("Selected OWP export does not match study.json")
    if (source.get("selection") == SKILL_SELECTION or "selection" in best) and (
        source.get("selection") != SKILL_SELECTION
        or best.get("selection") != SKILL_SELECTION
        or any(
            k not in best or k not in selection or best[k] != selection[k]
            for k in ("selection", "passed_gauges", "median_abs_bias_pct")
        )
    ):
        raise ValueError("Inconsistent validation skill in selected export")
    return model, source, config, best


def _check_regional_passes(saved, history, study):
    """Require a complete chronological fit and a fixed validation population."""
    check_regional_backend(saved, study)
    spec = study.get("response_fit", {})
    milestones = spec.get("evaluation_passes", [])
    if (
        not milestones
        or study.get("selection") != SKILL_SELECTION
        or saved["fingerprint"] != study.get("fingerprint")
        or history.pass_count.tolist() != milestones
        or [r["pass_count"] for r in saved["history"]] != milestones
        or [r["pass_count"] for r in saved["passes"]]
        != list(range(1, milestones[-1] + 1))
        or saved["progress"]["pass"] != milestones[-1]
    ):
        raise ValueError("Incomplete regional pass history")
    entries = []
    for basin in study.get("basins", [study]):
        counts = basin["validation_observations"]
        gauges = basin["gauges"]
        if not gauges or len(gauges) != len(counts):
            raise ValueError("Incomplete validation gauges in study inventory")
        entries.extend((g["location_id"], n) for g, n in zip(gauges, counts))
    if not entries or len(dict(entries)) != len(entries):
        raise ValueError("Ambiguous source validation gauges")
    return pd.Series(dict(entries)).sort_index()


def _skill_index(saved, history, best, reference):
    """Reconstruct the skill ranking, including all non-selected candidates."""
    metrics = pd.DataFrame(saved["validation_history"])
    by_epoch = metrics.groupby("epoch")
    if set(by_epoch.groups) != set(history.epoch):
        raise ValueError("Incomplete validation gauge record")
    ranks = []
    for row, committed in zip(history.to_dict("records"), saved["history"]):
        gauges = by_epoch.get_group(row["epoch"])
        valid = gauges.set_index("location_id").valid.sort_index()
        if not valid.index.is_unique or not valid.equals(reference):
            raise ValueError("Validation gauges or observation counts changed")
        if not gauges.pass_count.eq(row["pass_count"]).all():
            raise ValueError("Mismatched validation pass count")
        stats = validation_skill(gauges)
        if pd.isna(row["median_abs_bias_pct"]):
            row["median_abs_bias_pct"] = None
        if any(
            row[k] != stats[k] or committed[k] != stats[k]
            for k in ("passed_gauges", "median_nse", "median_abs_bias_pct")
        ):
            raise ValueError("Validation ranking differs from gauge records")
        ranks.append(validation_rank(stats))
    selected = min(range(len(ranks)), key=ranks.__getitem__)
    if validation_rank(best) != ranks[selected]:
        raise ValueError("Selected export disagrees with validation ranking")
    return selected


def _check_fit(run, epochs, model, best):
    """Bind the selected bundle to the committed validation decision."""
    saved = torch.load(run / "latest.pt", weights_only=True, map_location="cpu")
    history = pd.read_csv(run / "history.csv", float_precision="round_trip")
    if epochs is None:
        epochs = saved["epoch"]
    if (
        type(epochs) is not int
        or epochs < 1
        or saved["epoch"] != epochs
        or not np.isfinite(history.validation_loss).all()
        or history.epoch.tolist() != list(range(1, epochs + 1))
        or history.epoch.tolist() != [row["epoch"] for row in saved["history"]]
        or history.validation_loss.tolist()
        != [row["validation_loss"] for row in saved["history"]]
    ):
        raise ValueError("The training record is incomplete or inconsistent")
    if "selection" in best or "selection" in saved:
        if (
            saved.get("selection") != SKILL_SELECTION
            or best.get("selection") != SKILL_SELECTION
        ):
            raise ValueError("Unknown or inconsistent validation selection rule")
        reference = _check_regional_passes(saved, history, _json(run / "study.json"))
        index = _skill_index(saved, history, best, reference)
    else:
        index = history.validation_loss.idxmin()
    if (
        saved["fingerprint"] != model.fit_signature
        or saved["best_epoch"] != best["epoch"]
        or saved["best_loss"] != best["validation_loss"]
        or history.epoch[index] != best["epoch"]
        or history.validation_loss[index] != best["validation_loss"]
        or history.median_nse[index] != best["median_nse"]
        or any(
            not torch.equal(saved["best_model"][key], tensor)
            for key, tensor in model.state_dict().items()
        )
    ):
        raise ValueError(
            "Selected export disagrees with the best validation checkpoint"
        )


def _check_holdout(study, source, config):
    net = study.domain.network
    target = {key for field in IDENTITIES for key in getattr(net, field)}
    target.update(g.location_id for g in study.gauges)
    basins = source.get("basins", [source])
    if not basins:
        raise ValueError("Missing source basin inventory")
    for basin in basins:
        network = basin["network"]
        if not all(network[field] for field in IDENTITIES) or not basin["gauges"]:
            raise ValueError("Incomplete source basin inventory")
        ids = {key for field in IDENTITIES for key in network[field]}
        ids.update(g["location_id"] for g in basin["gauges"])
        overlap = target & ids
        if overlap:
            raise ValueError(f"Spatial overlap with training at {min(overlap)}")

    # Study already enforces a complete, contiguous hourly grid.
    times = study.domain.times
    starts = [times[getattr(study, p).start] for p in PHASES]
    edges = [times[0], *starts, times[-1] + HOUR]
    keys = ("start_utc", "train_start", "validation_start", "test_start")
    source_dates = [source[k] for k in keys]
    if list(CLOCK) != edges or list(CLOCK[:-1]) != list(pd.to_datetime(source_dates)):
        raise ValueError("Expected the common coastal UTC calendar and 720 h spin-up")
    check_test_period(study, config)


def _predict(model, study, device):
    # Match deployment precision on the CPU. Only the hydraulic solver moves.
    system = DistributedLSTM(model, study.domain).eval()
    if device == "cuda":
        system.channel.prepare_cuda(torch.device("cuda", torch.cuda.current_device()))
    discharge, residual = [], []
    for _, result in simulate(system, study.domain, slice(0, len(study.domain.times))):
        discharge.append(study.gauge_discharge(result.discharge_m3s))
        residual.append(result.residual_m3)
    return torch.cat(discharge, dim=1).numpy(), torch.cat(residual).numpy()


def _scores(study, predicted, balance):
    """Score each gauge on paired hours. Audit water on every simulated hour."""
    times = study.domain.times
    start = study.train.start
    phase = np.repeat(PHASES, [len(times[getattr(study, p)]) for p in PHASES])
    rows = []
    for gauge, y, q in zip(study.gauges, study.observed.numpy(), predicted):
        rows.append(
            pd.DataFrame(
                {
                    "time": times[start:],
                    "location_id": gauge.location_id,
                    "observed_m3s": y[start:],
                    "predicted_m3s": q[start:],
                    "phase": phase,
                    "balance_m3": balance[start:],
                }
            )
        )
    series = pd.concat(rows, ignore_index=True)
    areas = {g.location_id: g.area_km2 for g in study.gauges}
    scores = []
    for period in ("full", *PHASES):
        part = series if period == "full" else series[series.phase == period]
        metrics = gauge_metrics(part).set_index("location_id")
        paired = part.dropna(subset=["observed_m3s"])
        groups = paired.groupby("location_id")
        metrics["period"] = period
        metrics["start_utc"] = part.time.min()
        metrics["stop_exclusive_utc"] = part.time.max() + HOUR
        metrics["area_km2"] = metrics.index.map(areas)
        metrics["coverage_pct"] = 100 * metrics.valid / metrics.hours
        metrics["bias_m3s"] = groups.predicted_m3s.mean() - groups.observed_m3s.mean()
        metrics["observed_peak_m3s"] = groups.observed_m3s.max()
        metrics["predicted_peak_m3s"] = groups.predicted_m3s.max()
        metrics["max_abs_balance_m3"] = part.balance_m3.abs().max()
        scores.append(metrics.reset_index())
    return pd.concat(scores, ignore_index=True), series


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inputs(case, study):
    """Link prepared inputs and the USGS crosswalk when available."""
    manifest = _json(case)
    files = [case]
    for field in ("fabric", "forcings", "observations", "attributes"):
        if field in manifest:
            files.append(case.parent / manifest[field])
    sidecar = (case.parent / manifest["observations"]).with_suffix(".json")
    stations = {}
    if sidecar.is_file():
        files.append(sidecar)
        for station, data in _json(sidecar)["gauges"].items():
            stations[data["location_id"]] = station
        if set(stations) != {g.location_id for g in study.gauges}:
            raise ValueError("USGS station crosswalk disagrees with case gauges")
    return files, stations


def verify(run, case, output, device):
    with _publish(output) as stage:
        model, source, config, best = _source(run)
        # New runs keep bundles for all epochs, including those that lost.
        # Require the underlying training record before seeing the target.
        retained = source.get("epoch_exports") == "all"
        if retained:
            _check_fit(run, None, model, best)
        study = load_study(case)
        _check_holdout(study, source, config)
        _check_attributes(study.domain, config)
        files, stations = _inputs(case, study)
        files.extend(
            [run / "study.json", run / "best.json", config.parent / "selection.json"]
        )
        if retained:
            files.extend([run / "history.csv", run / "latest.pt"])
        files.extend(model.source_files)
        hashes = {str(p.resolve()): _sha256(p) for p in files}
        predicted, balance = _predict(model, study, device)
        metrics, series = _scores(study, predicted, balance)
        metrics["usgs_id"] = metrics.location_id.map(stations)
        metrics.to_csv(stage / "metrics.csv", index=False)
        series.to_csv(stage / "predictions.csv", index=False)
        provenance = {
            "run": str(run.resolve()),
            "best": best,
            "fit_signature": model.fit_signature,
            "model_sha256": model.digest().hex(),
            "case": str(case.resolve()),
            "usgs_by_location": stations,
            "input_sha256": hashes,
            "output_sha256": {
                name: _sha256(stage / name)
                for name in ("metrics.csv", "predictions.csv")
            },
            "lstm_device": "cpu",
            "routing_device": device,
            "spinup_hours": study.train.start,
            "scored_hours": len(balance) - study.train.start,
            "max_abs_balance_including_spinup_m3": float(abs(balance).max()),
            "phase_basis": "UTC calendar of the source fit. Space held out throughout.",
            "peak_basis": "Hours with valid observed discharge at each gauge.",
        }
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Hydraulic device"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    print(verify(**vars(args)).to_string(index=False))


if __name__ == "__main__":
    main()
