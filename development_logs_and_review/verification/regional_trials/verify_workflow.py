"""Run the production method on eight source gauges, then test four other sources.

Use a separate scratch directory and masked time periods. Validation at the eight
gauge outlets is the only information eligible to select a checkpoint.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pandas as pd
import torch
from owp_archive import load_archive
from owp_regional import train_regional
from owp_response import completed_evaluations
from panels import HERE, OUT, PANELS
from replay import PLAN, log
from score_owp_snow import _identities
from verify_coastal_holdout import _check_fit, _source

from neuralngen.distributed import training as tr
from neuralngen.distributed.__main__ import _check_attributes
from neuralngen.distributed.data import load_study
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR, SaintVenant

RUN = OUT / "production_pilot"


def masked(study, probe):
    cutoff = study.validation.stop
    # One masked placeholder obeys the existing Study split contract.
    part = slice(0, cutoff + 1)
    d = study.domain
    observations = study.observed[:, part].clone()
    if probe:
        observations[:, : study.validation.start] = torch.nan
    observations[:, cutoff:] = torch.nan
    return replace(
        study,
        observed=observations,
        test=slice(cutoff, cutoff + 1),
        domain=replace(d, times=d.times[part], forcing=d.forcing[:, part]),
    )


def prepare():
    source, probes = PANELS["pilot"]
    plan = json.loads(PLAN.read_text())
    assert set(source + probes) <= plan["train"].keys()
    assert not set(source + probes) & plan["holdout"].keys()
    # Initialize worker processes before the first CUDA call.
    with ProcessPoolExecutor(max_workers=5) as pool:
        train = [
            masked(s, False)
            for s in pool.map(load_archive, [plan["train"][g] for g in source])
        ]
        targets = [
            masked(s, True)
            for s in pool.map(load_study, [plan["train"][g] for g in probes])
        ]
    seen = set()
    for s, g in zip(train + targets, source + probes):
        assert s.camels_source["gauge_id"] == g
        names = _identities(s)
        assert seen.isdisjoint(names)
        seen.update(names)
        assert s.observed[:, s.test].isnan().all()
        assert s.domain.times[s.validation].equals(
            train[0].domain.times[train[0].validation]
        )
    return train, targets


def verify_targets(model, config, targets):
    # The spatial control follows the original target initialization clock.
    systems = []
    for s in targets:
        _check_attributes(s.domain, config)
        ch = SaintVenant(s.domain.network, proposal_factor=TRAINING_CFL_FACTOR)
        ch.prepare_cuda(torch.device("cuda:0"))
        systems.append(tr.DistributedLSTM(model, s.domain, channel=ch).eval())
    values = tr._evaluate_group(systems, targets, targets[0].validation)
    rows = []
    for result, s in zip(values, targets):
        metrics = result.metrics.copy()
        metrics["gauge"] = s.camels_source["gauge_id"]
        metrics["period"] = "probe"
        rows.append(metrics)
        tr._write_csv(RUN / f"probe_{metrics.gauge.iloc[0]}.csv", result.series)
    return pd.concat(rows, ignore_index=True)


def main():
    torch.set_num_threads(1)
    source, targets = prepare()
    log("fit gauges", len(source), "probes", len(targets))
    selected = train_regional(source, RUN)
    model, meta, config, best = _source(RUN)
    assert selected == config
    _check_fit(RUN, completed_evaluations(RUN, meta, 30), model, best)
    log("selected", best)
    record = {s.gauges[0].location_id: s.camels_source["gauge_id"] for s in source}
    rows = []
    for name in ("fitting", "validation"):
        d = pd.read_csv(RUN / f"{name}_history.csv")
        d["gauge"] = d.location_id.map(record)
        assert d.gauge.notna().all()
        d["period"] = "future" if name == "validation" else "fit"
        rows.append(d)
    probe = verify_targets(model, config, targets)
    probe["epoch"] = best["epoch"]
    probe["pass_count"] = rows[0][rows[0].epoch == best["epoch"]].pass_count.iloc[0]
    rows.append(probe)
    results = pd.concat(rows, ignore_index=True)
    results["passed"] = (results.nse >= 0.5) & (results.volume_bias_pct.abs() <= 25)
    results["selected"] = results.epoch == best["epoch"]
    results.to_csv(HERE / "workflow.csv", index=False, float_format="%.10g")
    print(
        results.groupby(["period", "pass_count"])
        .agg(
            gauges=("gauge", "size"),
            median_nse=("nse", "median"),
            passed=("passed", "sum"),
            bias=("volume_bias_pct", lambda x: x.abs().median()),
        )
        .round(4)
        .to_string()
    )
    history = pd.read_csv(RUN / "history.csv")
    history.to_csv(HERE / "workflow_passes.csv", index=False, float_format="%.10g")
    audit = pd.read_csv(
        RUN / f"runoff_audit-{best['epoch']:03d}.csv", dtype={"gauge_id": str}
    )
    audit.to_csv(HERE / "workflow_divides.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
