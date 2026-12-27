"""Freeze pilot weights. Vary validation rainfall and the incoming LSTM state.

The channel receives the identical antecedent history in every treatment.
All annual scores use the full leap water year. The event
windows are chosen on the original forecast and observations only.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import PLAN_DATA, PREFIX, ROOT
from independent import restore, selected
from owp_archive import _alternate
from paired_rain import FILE
from panels import HERE, OUT, PANELS, panel_case
from replay import log, save
from serial_channel import kernel, route

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR
from neuralngen.distributed.training import _chunks

NAME = "pilot_decade_carried_101_14"
HOURS = 8784


def stats(y, q):
    err = np.square(q - y)
    return {
        **score(y, q),
        "sse_at_zero_pct": 100 * np.nansum(err[y == 0]) / np.nansum(err),
        "sse_over_pct": 100 * np.nansum(err[q > y]) / np.nansum(err),
    }


def events(y, q):
    # One week centered on each peak, plus the week of greatest total error.
    # The latter requires complete observations for the whole window.
    total = np.convolve(np.square(y - q), np.ones(168), "valid")
    for key, start in [
        ("worst", np.nanargmax(total)),
        ("predicted", np.nanargmax(np.where(np.isfinite(y), q, np.nan)) - 84),
        ("observed", np.nanargmax(y) - 84),
    ]:
        a = int(np.clip(start, 0, len(y) - 168))
        yield key, slice(a, a + 168)


@torch.no_grad()
def forecast(job):
    g, nldas = job
    k = selected(NAME)
    model = restore(OUT / NAME / f"pass{k}.pt")
    study, _ = panel_case(PLAN_DATA["train"][g], g, "decade")
    d = study.domain
    a = study.validation.start
    period = slice(a, a + HOURS)
    time = d.times[period]
    assert time[0] == pd.Timestamp("2011-10-01 00:00")
    assert time[-1] == pd.Timestamp("2012-09-30 23:00")
    y = study.observed[0, period].numpy()
    with np.load(OUT / NAME / f"external{k}/{g}.npz") as f:
        assert f["digest"] == model.digest().hex()
        np.testing.assert_array_equal(f["divides"], d.network.divide_ids)
        local = f["local"]
    with np.load(OUT.parents[1] / f"regional_inputs/{g}_references.npz") as f:
        alternate = {
            "second_aorc": f["other"][-HOURS:],
            "nldas": nldas,
        }
    with np.load(ROOT / f"{NAME}_{k}/{g}_{a - PREFIX}.npz") as f:
        reference = f["q"][PREFIX:]
    state = None
    for chunk in _chunks(0, a):
        _, state = model(d.forcing[:, chunk], d.attributes, state)
    areas = np.array(d.network.area_km2) / 3.6
    samples = []
    detail = []
    trace = {"y": y, "time": time.to_numpy()}
    for mode in ("original", "reset", *alternate):
        weather = d.forcing[:1, period].clone()
        if mode in alternate:
            weather[0, :, 0] = torch.from_numpy(alternate[mode])
        rain = weather[0, :, 0].numpy()
        assert np.isfinite(rain).all() and rain.min() >= 0
        current = None if mode == "reset" else state
        values = []
        for chunk in _chunks(0, HOURS):
            x = weather[:, chunk].expand(len(d.attributes), -1, -1)
            depth, current = model(x, d.attributes, current)
            values.append(depth)
        depth = torch.cat(values, 1).numpy()
        if mode == "original":
            np.testing.assert_allclose(depth, local[:, period], atol=2e-6, rtol=2e-6)
        upstream = areas @ depth
        full = np.concatenate((local[:, a - PREFIX : a], depth), axis=1)
        q, audit = route(d.network, full, proposal_factor=TRAINING_CFL_FACTOR)
        q = q[PREFIX:] * areas.sum()
        if mode == "original":
            np.testing.assert_allclose(q, reference, atol=2e-5, rtol=2e-5)
        trace[f"{mode}_q"] = q
        trace[f"{mode}_p"] = rain
        trace[f"{mode}_direct"] = upstream
        meta = {"gauge": g, "mode": mode}
        samples.append(
            {
                **meta,
                **stats(y, q),
                "rain_mm": rain.sum(),
                "direct_nse": score(y, upstream)["nse"],
                "max_balance_m3": audit["max_balance_m3"],
            }
        )
        error = np.square(q - y)
        for label, w in events(y, reference):
            valid = np.isfinite(y[w])
            detail.append(
                {
                    **meta,
                    "event": label,
                    "utc": str(time[w.start]),
                    "valid": valid.sum(),
                    "rain_mm": rain[w].sum(),
                    "observation_mm": np.nansum(y[w]) / areas.sum(),
                    "direct_mm": upstream[w][valid].sum() / areas.sum(),
                    "routed_mm": q[w][valid].sum() / areas.sum(),
                    "peak_observed_cms": np.nanmax(y[w]),
                    "peak_simulated_cms": q[w][valid].max(),
                    "sse_pct": 100 * np.nansum(error[w]) / np.nansum(error),
                    "sse_pct_original": 100
                    * np.nansum(error[w])
                    / np.nansum((reference - y) ** 2),
                }
            )
        log(g, mode, round(samples[-1]["nse"], 3))
    save(ROOT / f"event/{g}.npz", **trace)
    return samples, detail


def main():
    torch.set_num_threads(1)
    kernel()
    # One pilot lacks the separate NLDAS CSV. Use the same aligned NetCDF
    # archive for every case, closing it before starting worker threads.
    index = pd.date_range("2011-10-01", periods=HOURS, freq="h")
    jobs = [
        (g, _alternate(FILE, g, index).total_precipitation.to_numpy(dtype=float))
        for g in PANELS["pilot"][0]
    ]
    with ThreadPoolExecutor(4) as pool:
        results, windows = zip(*pool.map(forecast, jobs))
    for records, key in [(results, "interventions"), (windows, "events")]:
        df = pd.DataFrame(chain.from_iterable(records))
        df.to_csv(HERE / f"{key}.csv", index=False, float_format="%.10g")
        if key == "interventions":
            print(
                df.groupby("mode").agg(nse=("nse", "median"), passed=("passed", "sum"))
            )
        else:
            print(df[(df.gauge == "08082700") & (df.event != "predicted")].round(5))


if __name__ == "__main__":
    main()
