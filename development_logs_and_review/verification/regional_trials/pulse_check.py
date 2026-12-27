"""Paired precipitation perturbations on the original WY2012 source climate.

Add 2 mm per hour for six hours at each quarter start, one intervention at
a time. Freeze the LSTM and measure extra local depth before channel routing.
A partial response can reflect lack of sensitivity, evaporation or retention.
Individual ratios are stress diagnostics, never optimized calibration targets.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from independent import restore
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log, model_for

from neuralngen.distributed import training as tr

DATES = ("2011-10-01", "2012-01-01", "2012-04-01", "2012-07-01")
HOURS = (6, 24, 168, 720, 2160)
EVENT_MM = 12.0
TOL = 0.05 * EVENT_MM
MODELS = ("72", "144", "162", "short", "decade")


def inputs(g, mode):
    if mode.isnumeric():
        epoch = {"72": 1, "144": 2, "162": 3}[mode]
        model = model_for(epoch)
        with np.load(OUT.parent / f"e{epoch}/{g}_local.npz") as data:
            assert model.digest().hex() == data["digest"] and g == data["gauge"]
            return (
                model,
                "original",
                "source",
                data["divide"],
                data["weights"],
                torch.from_numpy(data["weather"]),
                torch.from_numpy(data["attributes"]),
                pd.DatetimeIndex(data["time"]),
                data["local"],
            )
    (panel,) = (name for name, (a, b) in PANELS.items() if g in a + b)
    fitting = g in PANELS[panel][0]
    n = 14 if mode == "decade" else 51
    name = f"{panel}_{mode}_carried_101_{n}"
    model = restore(OUT / name / f"pass{n}.pt")
    case, _ = panel_case(
        json.loads(PLAN.read_text())["train"][g], g, mode if fitting else "short"
    )
    d = case.domain
    area = np.array(d.network.area_km2)
    stop = case.validation.stop
    with np.load(OUT / name / f"external{n}/{g}.npz") as data:
        assert model.digest().hex() == data["digest"] and g == data["gauge"]
        np.testing.assert_array_equal(d.network.divide_ids, data["divides"])
        assert data["start"] == d.times[0].isoformat()
        return (
            model,
            panel,
            "source" if fitting else "probe",
            data["divides"],
            area / area.sum(),
            d.forcing[0, :stop],
            d.attributes,
            d.times[:stop],
            data["local"],
        )


def advance(model, x, attr, state):
    total = []
    for cut in tr._chunks(0, len(x)):
        y, state = model(x[cut].expand(len(attr), -1, -1), attr, state)
        total.append(y)
    return torch.cat(total, 1), state


@torch.no_grad()
def measure(job):
    g, mode = job
    model, panel, role, ids, w, weather, a, clock, ref = inputs(g, mode)
    assert len(w) == len(a) == len(ids) and np.isclose(w.sum(), 1)
    assert clock[-1] == pd.Timestamp("2012-09-30 23:00")
    starts = clock.get_indexer(pd.to_datetime(DATES))
    assert min(np.diff(np.r_[starts, len(weather)])) >= HOURS[-1]
    _, state = advance(model, weather[: starts[0]], a, None)
    rows, anomalies = [], []
    for date, idx, end in zip(DATES, starts, (*starts[1:], len(clock)), strict=True):
        base = weather[idx:end]
        altered = base[: HOURS[-1]].clone()
        altered[:6, 0] += EVENT_MM / 6.0
        np.testing.assert_allclose(
            (altered[:, 0] - base[: len(altered), 0]).sum(), EVENT_MM, atol=1e-6
        )
        added, _ = advance(model, altered, a, state)
        control, state = advance(model, base, a, state)
        err = np.abs(control.numpy() - ref[:, idx:end])
        # The original hourly cache is split in 168 h blocks, independently
        # of these calendar boundaries. Record any arithmetic differences.
        assert err.max() < 0.001 and abs(w @ err.sum(1)) < 0.05
        delta = (added.double() - control[:, : len(altered)].double()).cumsum(1).numpy()
        assert np.isfinite(delta).all()
        h = {f"mm_{n}h": float(w @ delta[:, n - 1]) for n in HOURS}
        v = delta[:, -1]
        low, high = v < -TOL, v > EVENT_MM + TOL
        row = {
            "gauge": g,
            "model": mode,
            "panel": panel,
            "role": role,
            "date": date,
            "divides": len(a),
            "six_hour_kelvin": float(base[:6, 1].mean()),
            "six_hour_rain_mm": float(base[:6, 0].sum()),
            "max_control_error": err.max(),
            **h,
            "min_mm": v.min(),
            "max_mm": v.max(),
            "negative": low.sum(),
            "excess": high.sum(),
            "negative_area_pct": 100 * w[low].sum(),
            "excess_area_pct": 100 * w[high].sum(),
            "weak_area_pct": 100 * w[np.abs(v) < TOL].sum(),
            "local_abs_mm": float(w @ np.abs(v)),
        }
        rows.append(row)
        for j in np.flatnonzero(low | high):
            anomalies.append(
                {
                    "gauge": g,
                    "model": mode,
                    "panel": panel,
                    "role": role,
                    "date": date,
                    "divide_id": ids[j],
                    "area_pct": w[j] * 100,
                    **{f"mm_{n}h": delta[j, n - 1] for n in HOURS},
                }
            )
    log(g, mode, len(ids), len(anomalies))
    return rows, anomalies


def main():
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["original", "pilot", "confirm"])
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = json.loads(PLAN.read_text())
    views = args.group
    original = views == "original"
    gauges = list(data["train"]) if original else sum(PANELS[views], ())
    assert not set(gauges) & set(data["holdout"])
    assert set(gauges) <= set(data["train"])
    count = (
        pd.read_csv(
            HERE.parent / "regional_replay/local_fields.csv", dtype={"gauge": str}
        )
        .groupby("gauge")
        .divides.max()
    )
    jobs = [
        (g, mode)
        for mode in (MODELS[:3] if original else MODELS[3:])
        for g in sorted(gauges, key=lambda g: -count[g])
    ]
    results, anomalies = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows, events in pool.map(measure, jobs):
            results.extend(rows)
            anomalies.extend(events)
    df = pd.DataFrame(results)
    assert len(df) == len(jobs) * len(
        DATES
    ) and df.negative.sum() + df.excess.sum() == len(anomalies)
    fields = [
        "gauge",
        "model",
        "panel",
        "role",
        "date",
        "divide_id",
        "area_pct",
        *[f"mm_{n}h" for n in HOURS],
    ]
    for table, suffix in [
        (df, views),
        (pd.DataFrame(anomalies, columns=fields), views + "_flags"),
    ]:
        table.to_csv(HERE / f"pulse_{suffix}.csv", index=False, float_format="%.10g")
    print(
        df.groupby(["role", "model"])
        .agg(
            events=("gauge", "size"),
            trials=("divides", "sum"),
            first_day=("mm_24h", "median"),
            month=("mm_720h", "median"),
            quarter=("mm_2160h", "median"),
            negative=("negative", "sum"),
            excess=("excess", "sum"),
            check=("max_control_error", "max"),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
