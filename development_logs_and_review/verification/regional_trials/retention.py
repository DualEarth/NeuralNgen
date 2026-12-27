"""Assess how much the first nine years affect the following three years."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from independent import restore, selected
from panels import HERE, OUT
from replay import log

from neuralngen.distributed.training import _chunks

WINDOWS = (1, 7, 30, 90, 180, 365, 730, 1000)
TRIALS = ("carried", "slow", "cached")


@torch.no_grad()
def compare(args):
    name, number, path = args
    model = restore(path.parents[1] / f"pass{number}.pt")
    with np.load(path) as f:
        assert str(f["digest"]) == model.digest().hex()
        g = str(f["gauge"])
        if pd.Timestamp(str(f["start"])) != pd.Timestamp("2000-10-01"):
            return []
        local = f["local"]
        divide = f["divides"]
    with np.load(OUT.parent / f"e3/{g}_local.npz") as d:
        np.testing.assert_array_equal(divide, d["divide"])
        attributes = torch.from_numpy(d["attributes"])
        w = d["weights"]
    with np.load(OUT.parent / f"history/{g}.npz") as d:
        t = pd.DatetimeIndex(d["time"])
        x = torch.from_numpy(d["weather"]).expand(len(attributes), -1, -1)
        period = slice(int(d["fit"]), int(d["validation"]))
    start = t.get_loc(pd.Timestamp("2009-10-01"))
    assert period.start < start < period.stop
    # Compare equal-size windows at the same UTC hours, one continuation
    # from the archive start and one reset. The earlier forecast provides a
    # separate numeric control for the extra chunk boundary at 2009-10-01.
    full = None
    for cut in _chunks(0, start):
        _, full = model(x[:, cut], attributes, full)

    def extend(state):
        chunks = []
        for a, b in [(start, period.stop), (period.stop, len(t))]:
            for cut in _chunks(a, b):
                y, state = model(x[:, cut], attributes, state)
                chunks.append(y)
        return torch.cat(chunks, 1).numpy().astype(np.float64)

    reset = extend(None)
    true = extend(full)
    arithmetic = np.max(np.abs(true - local[:, start:]))
    change = reset - true
    area_change = w @ change
    fit = local[:, period].astype(np.float64)
    unit = (w @ fit).std()
    assert unit > 0
    result = []
    for days in WINDOWS:
        a = (days - 1) * 24
        b = a + 7 * 24
        assert b <= len(area_change)
        sample = change[:, a:b]
        local_norm = np.sqrt((sample**2).mean(1))
        # The identical denominator lets the area mean and local RMS be compared.
        result.append(
            {
                "name": name,
                "gauge": g,
                "start_day": days,
                "days": 7,
                "max_local_mm_h": np.abs(sample).max(),
                "area_rms_pct": 100
                * np.sqrt(np.square(area_change[a:b]).mean())
                / unit,
                "local_rms_pct": 100 * np.sqrt(w @ np.square(local_norm)) / unit,
                "area_above_1pct": 100 * float(w @ (local_norm > 0.01 * unit)),
                "gauge_depth_sd_mm_h": unit,
                "max_rechunk_change_mm_h": arithmetic,
            }
        )
    log(name, g, "day 365", round(result[5]["area_rms_pct"], 6))
    return result


def main():
    jobs = []
    for label in TRIALS:
        name = f"pilot_decade_{label}_101_14"
        num = selected(name)
        jobs.extend(
            (name, num, p) for p in (OUT / name / f"external{num}").glob("*.npz")
        )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(compare, jobs))
    df = pd.DataFrame([row for data in results for row in data]).sort_values(
        ["name", "gauge", "start_day"]
    )
    assert len(df) == len(TRIALS) * 8 * len(WINDOWS)
    df.to_csv(HERE / "retention.csv", index=False, float_format="%.10g")
    table = df.groupby(["name", "start_day"]).agg(
        median_area_pct=("area_rms_pct", "median"),
        worst_area_pct=("area_rms_pct", "max"),
        median_local_pct=("local_rms_pct", "median"),
        worst_local_pct=("local_rms_pct", "max"),
        above_1pct=("area_rms_pct", lambda x: (x > 1.0).sum()),
    )
    table.to_csv(HERE / "retention_summary.csv", float_format="%.10g")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
