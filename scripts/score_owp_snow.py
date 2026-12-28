"""Evaluate a completed OWP fit on the fixed CAMELS or NGIAB spatial holdout.

The full period excludes spin-up. The test period also excludes all dates
used for fitting and model selection. Each row describes one gauge.
"""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import ngiab_cases
import pandas as pd
import torch
from owp_response import completed_evaluations
from verify_coastal_holdout import (
    IDENTITIES,
    _check_fit,
    _inputs,
    _json,
    _scores,
    _sha256,
    _source,
)

from neuralngen.distributed.__main__ import _check_attributes, _publish
from neuralngen.distributed.data import load_study
from neuralngen.distributed.routing import SaintVenant
from neuralngen.distributed.training import (
    DistributedLSTM,
    _advance,
    _chunks,
    _fingerprint,
    _groups,
    _progress,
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
    ngiab = plan.get("collection") == "ngiab"
    if ngiab:
        # Native cases are identified by their outlets in study.json. The
        # registered USGS order is pinned before the first hydraulic solve.
        by_id = dict(zip(train, basins, strict=True))
    else:
        by_id = {b["camels_hourly"]["gauge_id"]: b for b in basins}
    if len(by_id) != len(basins) or by_id.keys() != train.keys():
        raise ValueError("Training gauges disagree with study.json")

    # Check the effective inputs to fitting and selection, including the
    # ordering of upstream divides. The trainer omits test data from this hash.
    fitted = set()
    keys = ("start_utc", "train_start", "validation_start", "test_start")
    calendar = [pd.Timestamp(source[k]) for k in keys]
    loader = load_study
    target_calendar = calendar
    stop = None
    if ngiab:
        loader = ngiab_cases.load_case
        stop = ngiab_cases.CLOCK[-1]
    elif source.get("response_fit", {}).get("version") == 2:
        from owp_archive import FIT, HOLDOUT_STOP, ORIGINAL, START, load_archive

        stop = pd.Timestamp(HOLDOUT_STOP)

        loader = load_archive
        target_calendar = list(pd.to_datetime(list(ORIGINAL)))
        extended = list(pd.to_datetime([START, FIT, *ORIGINAL[2:]]))
        if calendar != extended:
            raise ValueError("Unexpected regional source calendar")
    print(f"Verifying {len(train)} training cases against study.json", flush=True)
    for gauge, case in train.items():
        study = loader(case)
        basin = by_id[gauge]
        edges = [0, study.train.start, study.validation.start, study.test.start]
        if (
            list(study.domain.times[edges]) != calendar
            or (ngiab and "camels_hourly" in basin)
            or (
                not ngiab
                and (
                    not study.camels_source
                    or study.camels_source["gauge_id"] != gauge
                    or study.camels_source.get("history")
                    != basin["camels_hourly"].get("history")
                )
            )
            or (
                stop is not None
                and basin.get("validation_observations")
                != study.observed[:, study.validation].isfinite().sum(1).tolist()
            )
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
        study = ngiab_cases.load_case(case) if ngiab else load_study(case)
        if not ngiab and (
            not study.camels_source or study.camels_source["gauge_id"] != gauge
        ):
            raise ValueError(f"Holdout station mismatch for {gauge}")
        overlap = fitted & _identities(study)
        if overlap:
            raise ValueError(f"Spatial overlap with training at {min(overlap)}")
        times = study.domain.times
        edges = [0, study.train.start, study.validation.start, study.test.start]
        if (
            list(times[edges]) != target_calendar
            or (studies and not times.equals(studies[0].domain.times))
            or (stop is not None and times[-1] + pd.Timedelta(hours=1) != stop)
        ):
            raise ValueError(f"Expected common UTC calendar at {gauge}")
        check_test_period(study, config)
        _check_attributes(study.domain, config)
        studies.append(study)
    return studies


@torch.no_grad()
def _predict(model, studies, device, *, proposal_factor=1.0):
    # Keep the exported LSTM on CPU as in validation and batch the channels.
    systems = [
        DistributedLSTM(
            model,
            s.domain,
            channel=SaintVenant(s.domain.network, proposal_factor=proposal_factor),
        ).eval()
        for s in studies
    ]
    if device == "cuda":
        for system in systems:
            system.channel.prepare_cuda(
                torch.device("cuda", torch.cuda.current_device())
            )
    for group in _groups(systems, frozen=True):
        batch = studies[group]
        domains = [s.domain for s in batch]
        hours = len(domains[0].times)
        states = [None] * len(batch)
        flows = [torch.empty_like(s.observed) for s in batch]
        balances = torch.empty((len(batch), hours), dtype=torch.double)
        for window in _progress(list(_chunks(0, hours)), "Frozen holdout", "window"):
            outputs = _advance(systems[group], domains, states, window)
            for i, result in enumerate(outputs):
                states[i] = result.state
                flows[i][:, window] = batch[i].gauge_discharge(result.discharge_m3s)
                balances[i, window] = result.residual_m3
        for study, flow, balance in zip(batch, flows, balances):
            yield _scores(study, flow.numpy(), balance.numpy())


def _score_inputs(manifest, run, plan, source, model, config, studies):
    """Enumerate effective scoring files independently of existing provenance.

    The source weather and gauge records are checked by _cases through the
    study fingerprints, which intentionally exclude the source test year.
    """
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
    split = run.with_name(run.name + ".split.json")
    if split.is_file():
        files.append(split)
    if plan.get("collection") == "ngiab":
        files.append(ngiab_cases.REGISTRY)
    for path, study in zip(map(Path, plan["holdout"].values()), studies, strict=True):
        if plan.get("collection") == "ngiab":
            files.extend(_inputs(path, study)[0])
            continue
        case = _json(path)
        files.extend(
            path.parent / case[k] for k in ("fabric", "attributes") if k in case
        )
        for key in ("config", "forcing_file", "observation_file", "area_file"):
            files.append(Path(study.camels_source[key]))
    if source.get("response_fit", {}).get("version") == 2:
        files.extend(
            run / name
            for name in (
                "handoff.json",
                "transfer_check.csv",
                "source_audit.csv",
                "review_divides.csv",
                "passes.csv",
                "validation_history.csv",
                "fitting_history.csv",
            )
        )
        files.append(config.parent / "validation_divides.csv")
    return {str(p): _sha256(p) for p in sorted({f.resolve() for f in files})}


def _score_metadata(plan, model, source, best, epochs, device, studies):
    """Construct scored roles, clocks and hydraulics independently of the saved record."""
    targets = list(plan["holdout"])
    return {
        "best": best,
        **({"collection": plan["collection"]} if "collection" in plan else {}),
        "epochs": epochs,
        **(
            {"response_fit": source["response_fit"]} if "response_fit" in source else {}
        ),
        "fit_signature": model.fit_signature,
        "model_sha256": model.digest().hex(),
        "lstm_device": "cpu",
        "routing_device": device,
        "proposal_factor": source.get("response_fit", {}).get("proposal_factor", 1.0),
        "holdout_stop_exclusive": (
            studies[0].domain.times[-1] + pd.Timedelta(hours=1)
        ).isoformat()
        + "Z",
        "holdout_calendar": [
            study_time.isoformat() + "Z"
            for study_time in studies[0].domain.times[
                [
                    0,
                    studies[0].train.start,
                    studies[0].validation.start,
                    studies[0].test.start,
                ]
            ]
        ],
        "train": list(plan["train"]),
        "holdout": list(plan["holdout"]),
        "holdout_pairs_sharing_divides": [
            [targets[i], targets[j]]
            for i, a in enumerate(studies)
            for j, b in enumerate(studies[:i])
            if not set(a.domain.network.divide_ids).isdisjoint(
                b.domain.network.divide_ids
            )
        ],
        "spinup_hours": studies[0].train.start,
        "phase_basis": "Original holdout calendar. All periods withhold space, test also withholds time.",
        "passed": "Hourly NSE >= 0.5 and absolute volume bias <= 25%",
    }


def check_manifest_epochs(plan):
    # The original manifest labels its historical schedule. Each response
    # schedule records its own actual passes in the fitting metadata.
    if type(plan.get("epochs")) is not int or plan["epochs"] != 30:
        raise ValueError("Expected 30 epochs in the original snow manifest")


def _check_split(run, plan, *, regional):
    if plan.get("collection") == "ngiab":
        if not regional:
            raise ValueError("NGIAB scoring requires the persistent regional procedure")
    elif regional:
        check_manifest_epochs(plan)
    split = run.with_name(run.name + ".split.json")
    if regional and not split.is_file():
        raise ValueError("Regional scoring requires the original training split")
    if split.is_file() and _json(split) != {
        role: list(plan[role]) for role in ("train", "holdout")
    }:
        raise ValueError("Station order disagrees with the training split")


def _check_handoff(run, model, source, best):
    """Verify the actual bundle before reading any target hydrographs."""
    from owp_diagnostics import transfer_check

    record = _json(run / "handoff.json")
    epoch = best["epoch"]
    expected = {
        "model_sha256": model.digest().hex(),
        "selected_epoch": epoch,
        "pass_count": source["response_fit"]["evaluation_passes"][epoch - 1],
        "local_model_files": [
            p.relative_to(run.resolve()).as_posix() for p in model.source_files
        ],
        "source_validation": {
            k: best[k] for k in ("passed_gauges", "median_nse", "median_abs_bias_pct")
        },
    }
    if (
        model.source_epoch != epoch
        or not isinstance(record, dict)
        or any(record.get(k) != v for k, v in expected.items())
        or record.get("parity_check", {}).get("file") != "transfer_check.csv"
    ):
        raise ValueError("Regional handoff disagrees with selected export")
    actual = pd.read_csv(run / "transfer_check.csv", float_precision="round_trip")
    if not actual.equals(transfer_check(model)):
        raise ValueError("Transfer examples disagree with selected export")


def score(manifest, run, device, *, expected_plan=None):
    # Publishing a staging directory would otherwise create an empty run
    # and prevent the first training checkpoint from being installed.
    if not (run / "study.json").is_file():
        raise FileNotFoundError(run / "study.json")
    with _publish(run / "holdout") as stage:
        plan = _json(manifest)
        if "reserve" in plan:
            plan = ngiab_cases.read_plan(manifest)
        elif "collection" in plan:
            raise ValueError("Unexpected collection in snow manifest")
        if expected_plan is not None and plan != expected_plan:
            raise ValueError("Station manifest changed during training")
        model, source, config, best = _source(run)
        regional = source.get("response_fit", {}).get("version") == 2
        _check_split(run, plan, regional=regional)
        if regional and device != torch.device(source["routing_device"]).type:
            raise ValueError("Regional scoring requires the fitted routing backend")
        if plan.get("collection") != "ngiab" and type(plan["epochs"]) is not int:
            raise ValueError("Expected an integer epoch count in the snow plan")
        epochs = completed_evaluations(run, source, plan.get("epochs"))
        _check_fit(run, epochs, model, best)
        if regional:
            _check_handoff(run, model, source, best)
        studies = _cases(plan, source, config)
        hashes = _score_inputs(manifest, run, plan, source, model, config, studies)
        factor = source.get("response_fit", {}).get("proposal_factor", 1.0)
        predictions = _predict(model, studies, device, proposal_factor=factor)
        rows = []
        for gauge, result in zip_longest(plan["holdout"], predictions):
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
            **_score_metadata(plan, model, source, best, epochs, device, studies),
            "input_sha256": hashes,
            "output_sha256": {p.name: _sha256(p) for p in stage.glob("*.csv")},
        }
        (stage / "provenance.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return summary


def verified_summary(manifest, run, plan):
    """A regional restart may report completed results only after verification."""
    directory = run / "holdout"
    model, source, config, best = _source(run)
    if source.get("response_fit", {}).get("version") != 2:
        raise ValueError("Expected a completed regional v11 fit")
    _check_split(run, plan, regional=True)
    epochs = completed_evaluations(run, source, plan.get("epochs"))
    _check_fit(run, epochs, model, best)
    record = _json(directory / "provenance.json")
    names = {"metrics.csv", "summary.csv", *(f"{g}.csv" for g in plan["holdout"])}
    outputs = record.pop("output_sha256", {})
    if (
        not isinstance(outputs, dict)
        or set(outputs) != names
        or any(_sha256(directory / name) != outputs[name] for name in names)
    ):
        raise ValueError("Completed regional holdout does not match recorded results")
    studies = _cases(plan, source, config)
    # The regional launcher uses the same channel backend for fit and scoring.
    device = torch.device(source["routing_device"]).type
    expected = _score_metadata(plan, model, source, best, epochs, device, studies)
    inputs = record.pop("input_sha256", None)
    if record != expected:
        raise ValueError("Completed regional holdout metadata disagrees with the run")
    if inputs != _score_inputs(manifest, run, plan, source, model, config, studies):
        raise ValueError("Completed regional holdout inputs changed since scoring")
    return pd.read_csv(directory / "summary.csv", index_col="period")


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
