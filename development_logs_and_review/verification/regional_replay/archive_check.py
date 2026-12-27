"""Audit pre-2009 training extension, and cache source-only arrays for trials."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from diagnose import HERE
from owp_archive import load_archive
from replay import OUT, PLAN, log, save


def check(case):
    g, path = case
    s = load_archive(path)
    p = s.train
    v = s.validation
    base = OUT / f"e3/{g}_local.npz"
    with np.load(base) as d:
        cut = slice(v.stop - len(d["time"]), v.stop)
        np.testing.assert_array_equal(s.observed[0, cut].numpy(), d["observed"])
        np.testing.assert_array_equal(s.domain.forcing[0, cut].numpy(), d["weather"])
        np.testing.assert_array_equal(s.domain.times[cut].to_numpy(), d["time"])
        np.testing.assert_array_equal(s.domain.network.divide_ids, d["divide"])
        assert s.domain.forcing.stride(0) == 0 or len(s.domain.network) == 1
    assert s.camels_source["gauge_id"] == g
    weather = s.domain.forcing[0, : v.stop].numpy()
    observations = s.observed[0, : v.stop].numpy()
    assert np.isfinite(weather).all()
    save(
        OUT / f"history/{g}.npz",
        weather=weather,
        observed=observations,
        time=s.domain.times[: v.stop].to_numpy().astype("datetime64[ns]"),
        gauge=g,
        fit=p.start,
        validation=v.start,
    )
    changes = s.camels_source["history"]["replacements"]
    for change in changes:
        when = s.domain.times.get_loc(pd.Timestamp(change["utc"]).tz_localize(None))
        assert np.isnan(observations[when]) and when < p.stop
    row = {
        "gauge": g,
        "fit": p.stop - p.start,
        "labels": int(np.isfinite(observations[p]).sum()),
        "legacy_labels": int(np.isfinite(observations[p.stop - 24072 : p.stop]).sum()),
        "changes": len(changes),
        "max_7d_rain": pd.Series(weather[p, 0]).rolling(168).sum().max(),
        "old_max_7d_rain": pd.Series(weather[p.stop - 24072 : p.stop, 0])
        .rolling(168)
        .sum()
        .max(),
    }
    log("archive", row)
    return row, [{"gauge": g, **item} for item in changes]


def main():
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_text())
    assert not plan["train"].keys() & plan["holdout"].keys()
    with ProcessPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(check, plan["train"].items()))
    gauges, changes = zip(*records)
    pd.DataFrame(gauges).to_csv(HERE / "archive.csv", index=False, float_format="%.9g")
    pd.DataFrame([r for rows in changes for r in rows]).to_csv(
        HERE / "replacements.csv", index=False
    )
    print(pd.DataFrame(gauges).sum(numeric_only=True))


if __name__ == "__main__":
    main()
