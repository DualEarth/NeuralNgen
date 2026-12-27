"""Check shorter deployment histories at 13 development sources.

Use the fixed decade pass 14 at seed 101 in both panels. Vary only the start
of meteorological forcing. Gauge scores are calculated only in WY2012. All
earlier comparisons use paired model trajectories without prior observations.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import ROOT, solve
from independent import predict, restore
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log, save
from serial_channel import kernel

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def paired(job):
    panel, g = job
    name = f"{panel}_decade_carried_101_14"
    assert g in PANELS[panel][1] and g not in PANELS[panel][0]
    meta = json.loads((OUT / name / "config.json").read_text())
    assert g not in meta["source"] and g in meta["probe"]
    source = json.loads(PLAN.read_text())["train"][g]
    long, _ = panel_case(source, g, "decade")
    short, _ = panel_case(source, g, "short")
    k = long.validation.stop - short.validation.stop
    assert long.domain.times[k:].equals(short.domain.times)
    assert torch.equal(long.domain.forcing[:, k:], short.domain.forcing)
    assert torch.equal(long.domain.attributes, short.domain.attributes)
    torch.testing.assert_close(
        long.observed[:, long.validation],
        short.observed[:, short.validation],
        equal_nan=True,
    )
    net = long.domain.network
    assert short.domain.network.divide_ids == net.divide_ids
    model = restore(OUT / name / "pass14.pt")
    digest = model.digest().hex()
    with np.load(OUT / name / f"external14/{g}.npz") as f:
        assert f["digest"] == digest and f["gauge"] == g
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        assert f["start"] == short.domain.times[0].isoformat()
        old = f["local"]
    root = ROOT / f"{name}_14"
    assert (root / f"{g}_0.npz").exists()
    q0, _ = solve(net, old, TRAINING_CFL_FACTOR, 0, root, g)
    folder = OUT / "probe_memory" / name
    cache = folder / f"depth_{g}.npz"
    if not cache.exists():
        local = predict(long, model)
        save(
            cache,
            depth=local,
            divides=np.array(net.divide_ids),
            digest=digest,
            start=long.domain.times[0].isoformat(),
        )
        log("local", g, len(net))
    with np.load(cache) as f:
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        assert f["digest"] == digest and f["start"] == long.domain.times[0].isoformat()
        new = f["depth"]
    q1, _ = solve(net, new, TRAINING_CFL_FACTOR, 0, folder, g)
    q1 = q1[k:]
    new = new[:, k:]
    assert q0.shape == q1.shape and old.shape == new.shape
    area = np.array(net.area_km2)
    w = area / area.sum()
    windows = {"start": slice(0, 744)}
    t = short.domain.times
    for days in [0, 30, 90, 180, 365, 730]:
        first = 744 + days * 24
        windows[f"day_{days}"] = slice(first, first + 168)
    windows["WY2012"] = short.validation
    rows = []
    for label, cut in windows.items():
        x, y = old[:, cut].astype(float), new[:, cut].astype(float)
        a, b = q0[cut], q1[cut]
        l1 = w @ np.abs(x - y).sum(1)
        denom = w @ ((x + y) / 2).sum(1)
        record = {
            "panel": panel,
            "gauge": g,
            "period": label,
            "first": t[cut.start],
            "last": t[cut.stop - 1],
            "hours": len(a),
            "local_l1_mm": l1,
            "local_abs_pct": 100 * l1 / denom if denom > 0 else np.nan,
            "basin_l1_mm": np.abs(w @ (x - y)).sum(),
            "outlet_l1_mm": np.abs(a - b).sum() * 3.6 / area.sum(),
            "outlet_l1_pct": 200 * np.abs(a - b).sum() / (a + b).sum()
            if (a + b).sum() > 0
            else np.nan,
            "max_outlet_change_m3_s": np.abs(a - b).max(),
            "max_local_change_mm_h": np.abs(x - y).max(),
        }
        if label == "WY2012":
            obs = short.observed[0, cut].numpy()
            for tag, z in [("short", a), ("long", b)]:
                val = score(obs, z)
                for field in ["nse", "bias_pct", "passed"]:
                    record[field + "_" + tag] = val[field]
        rows.append(record)
    log("solved", g, rows[-1]["local_l1_mm"], rows[-1]["outlet_l1_mm"])
    return rows


def main():
    torch.set_num_threads(1)
    kernel()
    endpoints = pd.read_csv(
        HERE.parent / "regional_report/endpoints.csv", dtype={"gauge": str}
    )
    targets = endpoints[endpoints.period == "probe"].set_index("gauge")
    assert targets.index.is_unique and len(targets) == 13
    sizes = (
        pd.read_csv(
            HERE.parent / "regional_replay/local_fields.csv", dtype={"gauge": str}
        )
        .groupby("gauge")
        .divides.max()
    )
    stations = sorted(targets.index, key=lambda g: -sizes[g])
    jobs = [(targets.loc[g, "panel"], g) for g in stations]
    with ProcessPoolExecutor(max_workers=2) as pool:
        frame = pd.DataFrame(chain.from_iterable(pool.map(paired, jobs)))
    df = frame[frame.period == "WY2012"].set_index("gauge").loc[targets.index]
    for key in ["nse", "bias_pct", "passed"]:
        np.testing.assert_allclose(
            df[key + "_short"], targets[key + "_decade"], atol=1e-9, rtol=1e-8
        )
    frame.to_csv(HERE / "probe_memory.csv", index=False, float_format="%.12g")
    print(
        frame.groupby("period", sort=False)[
            ["local_l1_mm", "basin_l1_mm", "outlet_l1_mm"]
        ]
        .median()
        .to_string()
    )
    print(
        df[
            [
                "nse_short",
                "nse_long",
                "bias_pct_short",
                "bias_pct_long",
                "passed_short",
                "passed_long",
            ]
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
