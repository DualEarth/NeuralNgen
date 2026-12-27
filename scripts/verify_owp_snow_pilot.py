"""Repeat the short, eight-network source-only OWP development experiment.

Use --response to run the two-stage schedule. The historical defaults
initialize runoff for nine passes and fit three routed epochs through
December 30, 2009. Use the following 26 weeks at the eight
fitting watersheds for epoch selection. Apply the frozen model over those
same weeks and the following 26 weeks at four other historical training
watersheds. Both periods lie inside the original fitting calendar.
A separate lumped control uses the same inputs, stations and target masks.
The original spatial holdout remains separate.
"""

import argparse
import fcntl
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from owp_pilot_control import fit_control, fit_response_control, predict_control
from owp_response import completed_evaluations, train_response
from score_owp_snow import _identities
from verify_coastal_holdout import _check_fit, _sha256, _source

from neuralngen.distributed.__main__ import _check_attributes, _publish
from neuralngen.distributed.data import load_study
from neuralngen.distributed.diagnostics import gauge_metrics
from neuralngen.distributed.training import (
    DistributedLSTM,
    _evaluate_group,
    _fingerprint,
    _groups,
    train,
)

SOURCES = (
    "03455500",
    "02465493",
    "08050800",
    "02395120",
    "09508300",
    "01170100",
    "11451100",
    "08082700",
)
PROBES = ("03456500", "08023080", "03439000", "03364500")
EPOCHS = 3
START = pd.Timestamp("2008-12-01")
FIT = 31 * 24
VALIDATE = FIT + 52 * 168
SPLIT = VALIDATE + 26 * 168


def _shorten(study, gauge, probe):
    # Sources have a one-hour masked test placeholder. A probe has two
    # equally long evaluation blocks, each inside the historical fit period.
    end = SPLIT + (SPLIT - VALIDATE if probe else 1)
    if (
        not study.camels_source
        or study.camels_source["gauge_id"] != gauge
        or len(study.gauges) != 1
        or study.domain.times[0] != START
        or study.train.start != FIT
        or study.train.stop < end
    ):
        raise ValueError(f"Expected the original OWP training clock and gauge {gauge}")
    domain = replace(
        study.domain,
        times=study.domain.times[:end],
        forcing=study.domain.forcing[:, :end],
    )
    y = study.observed[:, :end].clone()
    if probe:
        y[:, :VALIDATE] = torch.nan
    else:
        y[:, SPLIT:] = torch.nan
    return replace(
        study,
        domain=domain,
        observed=y,
        train=slice(FIT, VALIDATE),
        validation=slice(VALIDATE, SPLIT),
        test=slice(SPLIT, end),
    )


def prepare(plan):
    ids = SOURCES + PROBES
    if not set(ids) <= plan["train"].keys() or set(ids) & plan["holdout"].keys():
        raise ValueError("All pilot stations must be in the original fitting pool")
    seen = set()
    studies = []
    for gauge in ids:
        study = _shorten(load_study(plan["train"][gauge]), gauge, gauge in PROBES)
        keys = _identities(study)
        if keys & seen:
            raise ValueError(f"Overlapping development networks at {gauge}")
        seen.update(keys)
        studies.append(study)
    return studies[: len(SOURCES)], studies[len(SOURCES) :]


def _score(folder, predictions, probes, epoch):
    """Score two intervals from a continuous simulation of each watershed."""
    if len(predictions) != len(PROBES) or len(probes) != len(PROBES):
        raise ValueError("Incomplete development probe evaluation")
    rows = []
    width = SPLIT - VALIDATE
    for gauge, study, series in zip(PROBES, probes, predictions):
        if not pd.DatetimeIndex(series.time).equals(study.domain.times[VALIDATE:]):
            raise ValueError(f"Incomplete probe record at {gauge}")
        for key, block in (
            ("space", series.iloc[:width]),
            ("space_time", series.iloc[width:]),
        ):
            rows.append(
                gauge_metrics(block).assign(usgs_id=gauge, epoch=epoch, period=key)
            )
        series.to_csv(folder / f"{gauge}.csv", index=False)
    metrics = pd.concat(rows, ignore_index=True)
    metrics["passed"] = (metrics.nse >= 0.5) & (metrics.volume_bias_pct.abs() <= 25)
    metrics.to_csv(folder / "metrics.csv", index=False)
    return metrics


def run(manifest, directory, *, device="cuda", response=False):
    sources, probes = prepare(json.loads(manifest.read_text()))
    fit = directory / "fit"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "fit.lock").open("a") as lock, _publish(
        directory / "development_probes"
    ) as stage:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if response:
            train_response(sources, fit, device=device)
        else:
            train(
                sources,
                fit,
                device=device,
                epochs=EPOCHS,
                pretrain=True,
                resume=(fit / "latest.pt").is_file(),
            )
        model, metadata, config, best = _source(fit)
        _check_fit(fit, completed_evaluations(fit, metadata, EPOCHS), model, best)
        # Freeze both models before simulating any of the four other basins.
        control, history = (fit_response_control if response else fit_control)(
            sources, device
        )
        chosen = int(history.loc[history.validation_loss.idxmin(), "epoch"])
        for study in probes:
            _check_attributes(study.domain, config)
        systems = [DistributedLSTM(model, s.domain).eval() for s in probes]
        routing_device = torch.device(metadata["routing_device"])
        if routing_device.type == "cuda":
            for system in systems:
                system.channel.prepare_cuda(routing_device)
        interval = slice(VALIDATE, probes[0].test.stop)
        results = []
        for group in _groups(systems):
            results.extend(_evaluate_group(systems[group], probes[group], interval))
        distributed = _score(stage, [r.series for r in results], probes, best["epoch"])
        control_dir = stage / "lumped"
        control_dir.mkdir()
        history.to_csv(control_dir / "history.csv", index=False)
        torch.save(control.state_dict(), control_dir / "weights.pt")
        lumped = _score(
            control_dir, list(predict_control(control, probes)), probes, chosen
        )
        metrics = pd.concat(
            [distributed.assign(model="distributed"), lumped.assign(model="lumped")],
            ignore_index=True,
        )
        metrics.to_csv(stage / "comparison.csv", index=False)
        record = {
            "best": best,
            "fit_signature": model.fit_signature,
            "model_sha256": model.digest().hex(),
            "source_gauges": SOURCES,
            "lumped_epoch": chosen,
            "lumped_sha256": control.digest().hex(),
            "series_sha256": {
                str(folder.relative_to(stage) / f"{g}.csv"): _sha256(
                    folder / f"{g}.csv"
                )
                for folder in (stage, control_dir)
                for g in PROBES
            },
            "probe_signatures": dict(zip(PROBES, map(_fingerprint, probes))),
            "validation_start": metadata["validation_start"],
            "later_start": metadata["test_start"],
            "stop_exclusive": str(probes[0].domain.times[-1] + pd.Timedelta(hours=1)),
        }
        (stage / "protocol.json").write_text(json.dumps(record, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path("/data/ngen/owp_snow/manifest.json")
    )
    parser.add_argument(
        "--response",
        action="store_true",
        help="Use the two-stage regional runoff schedule",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        run(args.manifest, args.directory, response=args.response).to_string(
            index=False
        )
    )
