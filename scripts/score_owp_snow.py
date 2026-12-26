"""Evaluate a completed OWP snow fit on the fixed spatial holdout.

The full period excludes spin-up. The test period also excludes all dates
used for fitting and model selection. Each row describes one gauge.
"""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import pandas as pd
import torch
from verify_coastal_holdout import (
    IDENTITIES,
    _check_fit,
    _json,
    _scores,
    _sha256,
    _source,
)

from neuralngen.distributed.__main__ import _check_attributes, _publish
from neuralngen.distributed.data import load_study
from neuralngen.distributed.training import (
    DistributedLSTM,
    _advance,
    _chunks,
    _fingerprint,
    _groups,
    check_test_period,
)


def _identities(study):
    ids = {key for field in IDENTITIES for key in getattr(study.domain.network, field)}
    return ids.union(g.location_id for g in study.gauges)


def _cases(plan, source, config):
    train, targets = plan["train"], plan["holdout"]
    if not train or not targets or train.keys() & targets.keys():
        raise ValueError(
            "Expected disjoint, nonempty training and holdout station sets"
        )
    basins = source.get("basins", [source])
    by_id = {b["camels_hourly"]["gauge_id"]: b for b in basins}
    if len(by_id) != len(basins) or by_id.keys() != train.keys():
        raise ValueError("Training gauges disagree with study.json")

    # Check the effective inputs to fitting and selection, including the
    # ordering of upstream divides. The trainer omits test data from this hash.
    fitted = set()
    keys = ("start_utc", "train_start", "validation_start", "test_start")
    calendar = [pd.Timestamp(source[k]) for k in keys]
    print(f"Verifying {len(train)} training cases against study.json", flush=True)
    for gauge, case in train.items():
        study = load_study(case)
        basin = by_id[gauge]
        edges = [0, study.train.start, study.validation.start, study.test.start]
        if (
            not study.camels_source
            or study.camels_source["gauge_id"] != gauge
            or list(study.domain.times[edges]) != calendar
            or _fingerprint(study) != basin["case_signature"]
            or any(
                list(getattr(study.domain.network, k)) != basin["network"][k]
                for k in IDENTITIES
            )
            or [g.location_id for g in study.gauges]
            != [g["location_id"] for g in basin["gauges"]]
        ):
            raise ValueError(f"Training case changed for {gauge}")
        fitted.update(_identities(study))

    # Nested holdouts may share channels with one another. They must remain
    # disjoint from every source network. Check them all before simulation.
    studies = []
    print(
        f"Checking {len(targets)} holdouts for spatial overlap with fitting", flush=True
    )
    for gauge, case in targets.items():
        study = load_study(case)
        if not study.camels_source or study.camels_source["gauge_id"] != gauge:
            raise ValueError(f"Holdout station mismatch for {gauge}")
        overlap = fitted & _identities(study)
        if overlap:
            raise ValueError(f"Spatial overlap with training at {min(overlap)}")
        times = study.domain.times
        edges = [0, study.train.start, study.validation.start, study.test.start]
        if list(times[edges]) != calendar or (
            studies and not times.equals(studies[0].domain.times)
        ):
            raise ValueError(f"Expected common UTC calendar at {gauge}")
        check_test_period(study, config)
        _check_attributes(study.domain, config)
        studies.append(study)
    return studies


@torch.no_grad()
def _predict(model, studies, device):
    # Keep the exported LSTM on CPU as in validation and batch the channels.
    systems = [DistributedLSTM(model, s.domain).eval() for s in studies]
    if device == "cuda":
        for system in systems:
            system.channel.prepare_cuda(
                torch.device("cuda", torch.cuda.current_device())
            )
    for group in _groups(systems):
        batch = studies[group]
        domains = [s.domain for s in batch]
        hours = len(domains[0].times)
        states = [None] * len(batch)
        flows = [torch.empty_like(s.observed) for s in batch]
        balances = torch.empty((len(batch), hours), dtype=torch.double)
        for window in _chunks(0, hours):
            outputs = _advance(systems[group], domains, states, window)
            for i, result in enumerate(outputs):
                states[i] = result.state
                flows[i][:, window] = batch[i].gauge_discharge(result.discharge_m3s)
                balances[i, window] = result.residual_m3
        for study, flow, balance in zip(batch, flows, balances):
            yield _scores(study, flow.numpy(), balance.numpy())


def score(manifest, run, device, *, expected_plan=None):
    with _publish(run / "holdout") as stage:
        plan = _json(manifest)
        if expected_plan is not None and plan != expected_plan:
            raise ValueError("Snow manifest changed during training")
        split = run.with_name(run.name + ".split.json")
        if split.is_file() and _json(split) != {
            role: list(plan[role]) for role in ("train", "holdout")
        }:
            raise ValueError("Station order disagrees with the training split")
        model, source, config, best = _source(run)
        if type(plan["epochs"]) is not int:
            raise ValueError("Expected an integer epoch count in the snow plan")
        _check_fit(run, plan["epochs"], model, best)
        studies = _cases(plan, source, config)
        files = [
            manifest,
            run / "study.json",
            run / "best.json",
            run / "history.csv",
            run / "latest.pt",
            config.parent / "selection.json",
            *model.source_files,
            *map(Path, plan["train"].values()),
            *map(Path, plan["holdout"].values()),
        ]
        if split.is_file():
            files.append(split)
        for path, study in zip(map(Path, plan["holdout"].values()), studies):
            case = _json(path)
            files.extend(
                path.parent / case[k] for k in ("fabric", "attributes") if k in case
            )
            for key in ("config", "forcing_file", "observation_file", "area_file"):
                files.append(Path(study.camels_source[key]))
        hashes = {str(p): _sha256(p) for p in sorted({f.resolve() for f in files})}
        rows = []
        for gauge, result in zip_longest(
            plan["holdout"], _predict(model, studies, device)
        ):
            if gauge is None or result is None:
                raise ValueError("Prediction count disagrees with the holdout plan")
            metrics, series = result
            rows.append(metrics.assign(usgs_id=gauge))
            series.to_csv(stage / f"{gauge}.csv", index=False)
            print(f"Scored {gauge}", flush=True)
        metrics = pd.concat(rows, ignore_index=True)
        metrics.to_csv(stage / "metrics.csv", index=False)
        summary = (
            metrics.assign(
                abs_bias=metrics.volume_bias_pct.abs(),
                passed=(metrics.nse >= 0.5) & (metrics.volume_bias_pct.abs() <= 25),
            )
            .groupby("period", sort=False)
            .agg(
                basins=("usgs_id", "size"),
                defined_nse=("nse", "count"),
                defined_bias=("abs_bias", "count"),
                median_nse=("nse", "median"),
                median_abs_bias_pct=("abs_bias", "median"),
                passed=("passed", "sum"),
            )
        )
        summary.to_csv(stage / "summary.csv")
        record = {
            "best": best,
            "epochs": plan["epochs"],
            "fit_signature": model.fit_signature,
            "model_sha256": model.digest().hex(),
            "lstm_device": "cpu",
            "routing_device": device,
            "train": list(plan["train"]),
            "holdout": list(plan["holdout"]),
            "holdout_pairs_sharing_divides": [
                [a.camels_source["gauge_id"], b.camels_source["gauge_id"]]
                for i, a in enumerate(studies)
                for b in studies[:i]
                if not set(a.domain.network.divide_ids).isdisjoint(
                    b.domain.network.divide_ids
                )
            ],
            "spinup_hours": studies[0].train.start,
            "phase_basis": "Source calendar. All periods withhold space, test also withholds time.",
            "passed": "Hourly NSE >= 0.5 and absolute volume bias <= 25%",
            "input_sha256": hashes,
            "output_sha256": {p.name: _sha256(p) for p in stage.glob("*.csv")},
        }
        (stage / "provenance.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    print(score(**vars(args)).to_string())


if __name__ == "__main__":
    main()
