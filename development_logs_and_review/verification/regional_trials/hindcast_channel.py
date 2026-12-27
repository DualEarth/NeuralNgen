"""Continuous nonlinear check of the 2008-origin forecast and its projection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hindcast import HISTORIES, RECORD, YEARS, cut
from hydraulic_score import solve
from independent import predict, restore
from panels import HERE, PANELS, panel_case
from replay import PLAN, log, save

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def predict_source(job):
    g, history, seed = job
    case = json.loads(PLAN.read_text())["train"][g]
    s, _ = panel_case(case, g, "decade")
    source = g in PANELS["pilot"][0]
    s = cut(s, history, source)
    d = s.domain
    stem = f"{history}_{seed}"
    model = restore(RECORD / f"{stem}.pt")
    folder = RECORD / stem
    cache = folder / f"local_{g}.npz"
    if not cache.is_file():
        depth = predict(s, model)
        save(
            cache,
            depth=depth,
            start=d.times[0].isoformat(),
            digest=model.digest().hex(),
            divide=np.array(d.network.divide_ids),
        )
    with np.load(cache) as f:
        assert (
            f["digest"] == model.digest().hex() and f["start"] == d.times[0].isoformat()
        )
        np.testing.assert_array_equal(f["divide"], d.network.divide_ids)
        depth = f["depth"]
        assert depth.shape == (len(d.network), s.validation.stop)
    q, audit = solve(d.network, depth, TRAINING_CFL_FACTOR, 0, folder, g)
    assert np.isfinite(q).all()
    rows = []
    for year in YEARS:
        t = d.times[: len(q)]
        k = (t >= f"{year - 1}-10-01") & (t < f"{year}-10-01")
        assert (
            k.sum() == (8784 if year == 2012 else 8760)
            and k.argmax() >= s.validation.start
        )
        obs = s.observed[0, : len(q)].numpy()[k]
        r = score(obs, q[k])
        rows.append(
            {
                "history": history,
                "seed": seed,
                "role": "future" if source else "probe",
                "gauge": g,
                "year": year,
                "hours": r.pop("valid"),
                **r,
                **audit,
            }
        )
    log("routed", stem, g, round(audit["seconds"], 3))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    gauges = sum(PANELS["pilot"], ())
    jobs = [(g, h, s) for h in HISTORIES for s in [101, 211, 353] for g in gauges]
    reference = pd.read_csv(HERE / "hindcast.csv", dtype={"gauge": str})
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        data = pd.DataFrame(chain.from_iterable(workers.map(predict_source, jobs)))
    result = data.merge(
        reference,
        on=["role", "history", "seed", "gauge", "year", "hours"],
        validate="one_to_one",
        suffixes=("", "_projected"),
    )
    assert len(result) == len(reference) == len(data) == 288
    result.to_csv(HERE / "hindcast_sv.csv", index=False, float_format="%.10g")
    table = result.groupby(["role", "year", "history"]).agg(
        scores=("gauge", "size"),
        passed=("passed", "sum"),
        median_nse=("nse", "median"),
        abs_bias=("bias_pct", lambda x: x.abs().median()),
        projected_passed=("passed_projected", "sum"),
        projected_nse=("nse_projected", "median"),
    )
    table.to_csv(HERE / "hindcast_sv_summary.csv", float_format="%.9g")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
