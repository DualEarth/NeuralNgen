"""Score terminal synthetic students against the hydraulic teacher and local truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import sleep

import numpy as np
import pandas as pd
import recovery
import torch
from anomaly import predict
from diagnose import score
from hydraulic_score import solve
from independent import restore
from local_fdc import PASSES, TEACHER, WORK, folder
from replay import log
from replay_fdc import energy, envelope
from serial_channel import kernel
from summarize_fdc import ARMS, HERE, SEEDS, load, write


def replay(data, arm, seed):
    net = data.domain.network
    g = data.camels_source["gauge_id"]
    area = np.asarray(net.area_km2)
    if arm == "teacher":
        with np.load(TEACHER.cache / f"{g}_teacher.npz") as local:
            np.testing.assert_array_equal(net.divide_ids, local["divide"])
            x = local["q"]
        out = WORK / "teacher"
    else:
        out = folder(seed, arm)
        model = restore(out / f"layers_{seed}_{PASSES}.pt")
        x = predict(data, model)
    out.mkdir(parents=True, exist_ok=True)
    # The original synthetic benchmark uses the default proposal factor.
    q, audit = solve(net, x, 1.0, 0, out, g)
    if arm == "teacher":
        with np.load(TEACHER.cache / f"{g}_outlet.npz") as f:
            np.testing.assert_allclose(q, f["q"], atol=1e-8, rtol=1e-7)
    result = []
    for period, cut in [("fit", data.train), ("future", data.validation)]:
        y = data.observed[0, cut].numpy()
        assert np.isfinite(y).all()
        record = score(y, q[cut])
        obs, sim = np.stack((y, q[cut])) * 3.6 / area.sum()
        record["fdc_std"] = energy(sim, obs) / (obs.std() + 0.05)
        record["abs_bias_pct"] = abs(record["bias_pct"])
        checks, _ = envelope(x[:, cut], area / area.sum(), obs, sim)
        result.append(
            {
                "arm": arm,
                "seed": seed,
                "gauge": g,
                "period": period,
                "balance_m3": audit["max_balance_m3"],
                **record,
                **checks,
            }
        )
    return result


def wait_for(path, status):
    while not path.is_file():
        state = (WORK / f"{status}.status").read_text().strip()
        if state and state != "running" and not path.exists():
            raise RuntimeError(f"{path} missing after {status} exited")
        sleep(3)


def summarize(df):
    divides = pd.concat(
        [load(HERE / f"local_divides_{s}.csv") for s in SEEDS], ignore_index=True
    )
    networks = pd.concat(
        [load(HERE / f"local_networks_{s}.csv") for s in SEEDS], ignore_index=True
    )
    assert len(divides) == 116 * 2 * len(SEEDS) * len(ARMS)
    joined = df.merge(
        networks,
        on=["arm", "seed", "gauge", "period"],
        validate="one_to_one",
        suffixes=("_outlet", "_local"),
    )
    assert len(joined) == len(networks) == 8 * 2 * len(ARMS) * len(SEEDS)
    for keys, label in [
        (["period", "arm"], "summary"),
        (["period", "arm", "seed"], "by_seed"),
    ]:
        stats = joined.groupby(keys).agg(
            gauges=("gauge", "size"),
            outlet_passed=("passed_outlet", "sum"),
            outlet_nse=("nse", "median"),
            outlet_abs_bias_pct=("abs_bias_pct", "median"),
            outlet_fdc_std=("fdc_std", "median"),
            observed_outside_pct=("observed_outside_pct", "median"),
            mean_depth_nse=("mean_depth_nse", "median"),
            spatial_skill=("anomaly_skill", "median"),
            local_passed=("passed_local", "sum"),
            amplitude=("anomaly_amplitude", "median"),
            flat_passed=("flat_passed", "sum"),
        )
        more = (
            divides.assign(abs_bias=divides.bias_pct.abs())
            .groupby(keys)
            .agg(
                divides=("divide", "size"),
                local_nse=("nse", "median"),
                local_abs_bias_pct=("abs_bias", "median"),
                local_fdc_std=("fdc_std", "median"),
                check=("passed", "sum"),
            )
        )
        out = stats.join(more)
        assert (out.local_passed == out.check).all()
        out = out.drop(columns="check")
        write(out.reset_index(), "local_" + label)
        if label == "summary":
            print(out.round(5).to_string())


def main(check):
    torch.set_num_threads(1)
    studies, _ = recovery.prepare(TEACHER)
    kernel()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:

        def submit(arm, seed):
            jobs = [pool.submit(replay, s, arm, seed) for s in studies]
            return pd.DataFrame([item for j in jobs for item in j.result()])

        teacher = submit("teacher", 0)
        assert (teacher.nse > 1 - 1e-10).all()
        assert (teacher.fdc_std < 1e-8).all()
        log("CPU teacher matched the hydraulic target in every basin")
        if check:
            return
        for seed in SEEDS:
            status = "local" if seed == 101 else "repeat"
            for arm in ARMS:
                wait_for(folder(seed, arm) / "done", status)
                rows.append(submit(arm, seed))
                log("hydraulic teacher scores", arm, seed)
            wait_for(HERE / f"local_networks_{seed}.csv", status)
    df = pd.concat(rows, ignore_index=True)
    write(df, "local_outlets")
    summarize(df)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
