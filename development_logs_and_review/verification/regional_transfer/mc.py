"""Run the pinned t-route channel kernel on identical exported lateral flows."""

import argparse
import ctypes
import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from diagnose import CHECKS, SCRATCH, VERSION

HERE = Path(__file__).resolve().parent
WORK = SCRATCH / "transfer"
# hours, channel loading and graph are identical across engines.
SETTINGS = {
    "mc5": (12, True, False),
    "mc10": (6, True, False),
    "raw5": (12, False, False),
    "delay5": (12, True, True),
}


@lru_cache(maxsize=1)
def kernel():
    lib = ctypes.CDLL(str(WORK / "network_init.so"))
    f = lib.network
    i = ctypes.c_int
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    f.argtypes = [i, i, i, i, i32, f32, f32, f64, i32]
    f.restype = None
    return f


def route(lat, params, down, steps, delay=False):
    sites, hours = lat.shape
    down = np.ascontiguousarray(down, dtype=np.int32)
    assert down.shape == (sites,) and hours > 0 and steps > 0
    assert ((down == -1) | ((down > np.arange(sites)) & (down < sites))).all()
    assert (
        params.shape == (sites, 8) and np.isfinite(params).all() and np.min(params) > 0
    )
    assert np.isfinite(lat).all() and lat.min() >= 0
    out = np.full((hours, 3), np.nan)
    code = np.zeros(3, dtype=np.int32)
    kernel()(
        sites,
        hours,
        steps,
        int(delay),
        down + 1,
        np.ascontiguousarray(params, dtype=np.float32),
        np.ascontiguousarray(lat.T, dtype=np.float32),
        out,
        code,
    )
    if code.any() or not np.isfinite(out).all() or out.min() < -1e-12:
        raise RuntimeError(f"Invalid t-route result at [reach, step, hour] {code}")
    return out.T


def experiment():
    source = json.loads(VERSION.joinpath("study.json").read_text())
    plan = json.loads(Path("/data/ngen/owp_snow/manifest.json").read_text())
    cases = {b["camels_hourly"]["gauge_id"]: b for b in source["basins"]}
    assert (
        list(cases) == list(plan["train"]) and not cases.keys() & plan["holdout"].keys()
    )
    return cases


def parameters(gauge, net):
    file = Path("/data/ngen/owp_snow") / gauge / "network.sqlite"
    with closing(sqlite3.connect(f"file:{file}?mode=ro", uri=True)) as db:
        side = dict(db.execute('select id,ChSlp from "flowpath-attributes"'))
    raw = np.array([side[k] for k in net["reach_ids"]])
    sec = net["section"]
    bw = np.array(net["width_m"])
    tw = np.array(sec["top_width_m"])
    height = np.array(sec["bankfull_depth_m"])
    z = (tw - bw) / (2 * height)
    np.testing.assert_allclose(raw, z, rtol=1e-5, atol=1e-6)
    # The pinned kernel explicitly uses z = 1 / cs and Y = (tw-bw)/(2*z).
    adjusted = np.column_stack(
        (
            net["length_m"],
            bw,
            tw,
            sec["floodplain_width_m"],
            net["manning_n"],
            sec["floodplain_n"],
            1 / z,
            net["slope"],
        )
    )
    as_is = adjusted.copy()
    as_is[:, 6] = raw
    return adjusted, as_is


def execute(job):
    gauge, info, epoch, setting = job
    steps, proper, delay = SETTINGS[setting]
    net = info["network"]
    p = parameters(gauge, net)[0 if proper else 1]
    fn = WORK / f"init_e{epoch}_{gauge}_{setting}.npz"
    start = monotonic()
    with np.load(SCRATCH / f"e{epoch}/{gauge}_reference.npz") as d:
        assert info["case_signature"] == d["signature"]
        np.testing.assert_array_equal(net["divide_ids"], d["divide"])
        if fn.exists():
            with np.load(fn) as saved:
                assert (
                    saved["digest"] == d["digest"]
                    and saved["signature"] == d["signature"]
                )
                return None
        rate = d["local"] * (np.array(net["area_km2"])[:, None] / 3.6)
        np.testing.assert_allclose(rate.sum(0), d["direct"], atol=1e-12)
        assert rate.shape == (len(net["downstream"]), 33600)
        begin = monotonic()
        result = route(rate, p, net["downstream"], steps, delay)
        temp = fn.with_suffix(".tmp.npz")
        np.savez(
            temp,
            q=result,
            digest=d["digest"],
            signature=d["signature"],
            gauge=gauge,
            solve_s=monotonic() - begin,
        )
        temp.replace(fn)
        return (
            epoch,
            setting,
            gauge,
            len(p),
            round(monotonic() - start, 2),
            round(float(100 * (result[0].sum() / rate.sum() - 1)), 3),
        )


def synthetic():
    # A single confluence with two equal 1 km headwaters and a 2 km trunk.
    p = np.array([[1000, 6, 10, 30, 0.05, 0.1, 0.8, 0.002]] * 3)
    p[2, 0] = 2000
    down = np.array([2, 2, -1])
    lat = np.zeros((3, 720))
    rows = []
    for n in (6, 12, 24):
        assert not route(lat, p, down, n).any()
        steady = np.ones_like(lat) * 0.45
        o = route(steady, p, down, n)
        np.testing.assert_allclose(o[0, -1], 1.35, rtol=0.002)
        for q in (0.001, 0.1, 1.0, 10.0, 100.0):
            x = lat.copy()
            x[0, 72:75] = q
            res = route(x, p, down, n)
            y = lat.copy()
            y[1, 72:75] = q
            np.testing.assert_array_equal(route(y, p, down, n), res)
            assert res[0, :72].max() == 0
            rows.append(
                {
                    "dt_s": 3600 / n,
                    "pulse_m3s": q,
                    "hours": len(res[0]),
                    "residual_pct": 100 * (res[0].sum() / x.sum() - 1),
                    "steady_relative_error": o[0, -1] / 1.35 - 1,
                    "peak_hour": res[0].argmax() - 72,
                    "peak_m3s": res[0].max(),
                    "end_m3s": res[-1, -1],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "mc_checks.csv", index=False, float_format="%.10g")
    print(df.round(6).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--settings", nargs="+", choices=tuple(SETTINGS), default=["mc5"])
    p.add_argument(
        "--epochs", nargs="+", type=int, choices=tuple(CHECKS), default=[3, 2, 1]
    )
    p.add_argument("--sites", nargs="+")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        return synthetic()
    data = experiment()
    sites = args.sites or sorted(
        data, key=lambda g: -len(data[g]["network"]["area_km2"])
    )
    jobs = [
        (g, data[g], e, s) for s in args.settings for e in args.epochs for g in sites
    ]
    start = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(execute, jobs):
            if item:
                print(*item, flush=True)
    print("complete", len(jobs), round(monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
