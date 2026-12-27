"""Frozen source-only forecast through the pinned t-route transfer driver.

Use the complete weather chronology at fitting gauges, and the original
December 2008 initialization at spatial development gauges. Only the internal
source temporal validation statistics can select the development checkpoint.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from diagnose import score
from mc import experiment, parameters, route
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log, save
from trial_table import read

from neuralngen.distributed import training as tr
from neuralngen.distributed.owp import OWPLSTM


def restore(weights):
    sd = torch.load(weights, weights_only=True, map_location="cpu")
    model = OWPLSTM(
        sd["input_mean"], sd["input_std"], sd["output_mean"], sd["output_std"]
    )
    model.load_state_dict(sd)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict(study, model):
    series = []
    state = None
    d = study.domain
    for a, b in [
        (0, study.train.stop),
        (study.validation.start, study.validation.stop),
    ]:
        for cut in tr._chunks(a, b):
            y, state = model(d.forcing[:, cut], d.attributes, state)
            series.append(y)
    return torch.cat(series, 1).numpy()


def run(job):
    name, num, g = job
    trial = OUT / name
    config = json.loads((trial / "config.json").read_text())
    assert config["recipe"]["timing"] != "lumped"
    folder = trial / f"external{num}"
    train = g in config["source"]
    clock = config["clock"] if train else "short"
    md = experiment()[g]
    plan = json.loads(PLAN.read_text())
    case = plan["train"][g]
    s, _ = panel_case(case, g, clock)
    end = s.validation.stop
    net = md["network"]
    assert tuple(net["divide_ids"]) == s.domain.network.divide_ids
    area = np.array(net["area_km2"])
    prep, _ = parameters(g, net)
    model = restore(trial / f"pass{num}.pt")
    digest = model.digest().hex()
    cache = folder / f"{g}.npz"
    if not cache.is_file():
        local = predict(s, model)
        inflows = local * (area[:, None] / 3.6)
        q = route(inflows, prep, net["downstream"], 12)[0]
        # The weather start and gauge mask are recorded independently.
        save(
            cache,
            digest=digest,
            local=local,
            q=q,
            direct=inflows.sum(0),
            start=s.domain.times[0].isoformat(),
            split=s.validation.start,
            gauge=g,
            divides=np.array(net["divide_ids"]),
        )
    with np.load(cache) as f:
        assert (
            f["digest"] == digest
            and f["gauge"] == g
            and f["split"] == s.validation.start
        )
        assert f["start"] == s.domain.times[0].isoformat()
        assert f["q"].shape == (end,)
        np.testing.assert_array_equal(f["divides"], net["divide_ids"])
        q, direct = f["q"], f["direct"]
    parts = (
        {"fit": s.train, "future": s.validation} if train else {"probe": s.validation}
    )
    rows = []
    for part, idx in parts.items():
        y = s.observed[0, idx].numpy()
        for label, pred in [("direct", direct), ("mc5", q)]:
            rows.append(
                {
                    "name": name,
                    "pass_count": num,
                    "gauge": g,
                    "period": part,
                    "mode": label,
                    "start": s.domain.times[0].date().isoformat(),
                    "digest": digest,
                    **score(y, pred[idx]),
                }
            )
    return rows


def selected(name):
    trial = OUT / name
    assert trial.joinpath("done").is_file()
    frame, _ = read(trial)
    (num,) = frame.loc[frame.selected, "pass_count"]
    return int(num)


def summary():
    tables = []
    for file in sorted(OUT.glob("*/external*/mc.csv")):
        d = pd.read_csv(file, dtype={"gauge": str})
        assert d.name.nunique() == 1 and d.pass_count.nunique() == 1
        tables.append(d)
    if not tables:
        return
    df = pd.concat(tables, ignore_index=True)
    df.to_csv(HERE / "independent_gauges.csv", index=False, float_format="%.10g")
    t = (
        df.groupby(["name", "pass_count", "period", "mode"])
        .agg(
            gauges=("gauge", "size"),
            passed=("passed", "sum"),
            nse=("nse", "median"),
            absolute_bias_pct=("bias_pct", lambda x: x.abs().median()),
            median_lag=("lag_h", "median"),
        )
        .reset_index()
    )
    t.to_csv(HERE / "independent_summary.csv", index=False, float_format="%.10g")
    print(t.loc[t["mode"] == "mc5"].round(4).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        num = selected(name)
        panel = name.split("_")[0]
        a, b = PANELS[panel]
        sites = a + b
        assert set(sites) <= experiment().keys()
        log("independent five-minute routing", name, num, len(sites))
        jobs = [(name, num, g) for g in sites]
        target = OUT / name / f"external{num}/mc.csv"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(run, jobs))
        df = pd.DataFrame([row for part in records for row in part])
        tr._write_csv(target, df)
        log("complete", name, num)
    summary()


if __name__ == "__main__":
    main()
