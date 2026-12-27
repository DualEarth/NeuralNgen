"""Propagate a one-year weather perturbation through a frozen divide model."""

from argparse import ArgumentParser
from time import monotonic

import numpy as np
import pandas as pd
import torch
from inventory import (
    CACHE,
    HERE,
    LABELS,
    N_FIT,
    N_VAL,
    PILOT,
    ROOT,
    WARM,
    YEAR,
    frozen,
    panels,
)

# Jan 1, 2010 and Jan 1, 2011. Only the intervening year's weather is changed.
BEGIN, END, STOP = WARM + YEAR, WARM + 2 * YEAR, WARM + N_FIT + N_VAL
BREAKS = (0, 1, 7, 28, 84, 182, 273, 365, 548, 639)
PROBES = ("identical", "previous_year", "wetter", "warmer", "reset")
KEYS = ["gauge", "pass_count", "probe", "from_day"]


def perturb(weather):
    """All rows use real meteorology before 2010 and after 2010."""
    result = weather[BEGIN:END].expand(1 + len(PROBES), -1, -1).clone()
    result[2] = weather[BEGIN - YEAR : BEGIN]
    result[3, :, 0] *= 1.20
    result[4, :, 1] += 2
    return result


def state_distance(states, weights):
    result = []
    for z in states:
        z = z[0].reshape(1 + len(PROBES), len(weights), -1)
        delta = z[1:].double() - z[:1].double()
        result.append((delta.square().mean(-1) @ weights).sqrt())
    return result


def advance(model, weather, a, states=None):
    """Run all variants as contiguous rows, conserving the basin's divide order."""
    n = len(a)
    m = weather.shape[0]
    features = a.repeat(m, 1)
    z = []
    for i in range(0, weather.size(1), 168):
        x = weather[:, i : i + 168].repeat_interleave(n, 0)
        q, states = model(x, features, states)
        z.append(q.reshape(m, n, -1).double())
    return torch.cat(z, dim=2), states


@torch.no_grad()
def experiment(data, model, epoch):
    gauge = data["gauge"]
    w = data["weights"]
    p = data["weather"]
    a = data["attributes"]
    x = perturb(p)
    m = x.shape[0]
    _, initial = advance(model, p[None, :BEGIN], a)
    q2010, states = advance(model, x, a, tuple(z.repeat(1, m, 1) for z in initial))
    # Reset after the perturbed year, keeping the first actual 2011 hour.
    for z in states:
        z[:, -len(w) :] = 0.0
    assert END + 24 * BREAKS[-1] == STOP
    rows = []
    baseline = []
    cumulative = (q2010[1:] - q2010[:1]).sum(2) @ w
    precipitation = x[:, :, 0].sum(1)
    temperature = x[:, :, 1].mean(1)
    for start_day, stop_day in zip(BREAKS[:-1], BREAKS[1:]):
        start, stop = (END + d * 24 for d in (start_day, stop_day))
        hidden, cell = state_distance(states, w)
        q, states = advance(model, p[None, start:stop].expand(m, -1, -1), a, states)
        q0 = w @ q[0]
        baseline.append(q0)
        local = q[1:] - q[:1]
        delta = w @ local
        rms = delta.square().mean(1).sqrt()
        local_rms = (local.square().mean(2) @ w).sqrt()
        volume = delta.sum(1)
        local_abs = local.abs().sum(2) @ w
        one = stop - start
        for i, probe in enumerate(PROBES):
            rows.append(
                {
                    "gauge": gauge,
                    "pass_count": LABELS[epoch],
                    "probe": probe,
                    "from_day": start_day,
                    "to_day": stop_day,
                    "hours": one,
                    "divides": len(a),
                    "delta_p_mm": float(precipitation[i + 1] - precipitation[0]),
                    "delta_t_k": float(temperature[i + 1] - temperature[0]),
                    "delta_2010_mm": float(cumulative[i]),
                    "hidden_rms_start": float(hidden[i]),
                    "cell_rms_start": float(cell[i]),
                    "reference_mm": float(q0.sum()),
                    "change_mm": float(volume[i]),
                    "local_abs_change_mm": float(local_abs[i]),
                    "direct_rms_mm_h": float(rms[i]),
                    "local_rms_mm_h": float(local_rms[i]),
                }
            )
    frame = pd.DataFrame(rows)
    direct = torch.cat(baseline)
    sigma = float(direct.std(unbiased=False))
    target = data["targets"][END:STOP]
    sigma_obs = float(target[target.isfinite()].std(unbiased=False))
    frame["reference_sd_mm_h"] = sigma
    frame["observed_sd_mm_h"] = sigma_obs
    frame["direct_rms_per_sd"] = frame.direct_rms_mm_h / sigma if sigma else np.nan
    frame["local_rms_per_sd"] = frame.local_rms_mm_h / sigma if sigma else np.nan
    frame["direct_rms_per_obs_sd"] = frame.direct_rms_mm_h / sigma_obs
    return frame


def run(epochs, gauges):
    torch.set_num_threads(1)
    cache = CACHE / "weather"
    cache.mkdir(exist_ok=True)
    for epoch in epochs:
        model = frozen(epoch)
        for data in panels(gauges):
            target = cache / f"{epoch}-{data['gauge']}.csv"
            if target.exists():
                continue
            start = monotonic()
            f = experiment(data, model, epoch)
            temp = target.with_suffix(".temp")
            f.to_csv(temp, index=False)
            temp.replace(target)
            selected = f[f.from_day == 365]
            print(
                epoch,
                data["gauge"],
                len(data["weights"]),
                round(monotonic() - start, 1),
                dict(zip(selected.probe, selected.direct_rms_per_sd.round(6))),
                flush=True,
            )


def summarize():
    frames = []
    for source in sorted((CACHE / "weather").glob("*.csv")):
        frames.append(pd.read_csv(source, dtype={"gauge": str}))
    results = pd.concat(frames, ignore_index=True).sort_values(KEYS)
    assert not results.duplicated(KEYS).any()
    baseline = results[results.probe == "identical"]
    assert (baseline.direct_rms_mm_h == 0).all() and (
        baseline.local_rms_mm_h == 0
    ).all()
    # Changing the batch shape or the chunk boundaries may change rounding.
    # Compare the untouched rows against the separate single-network archive.
    records = []
    for (gauge, count), frame in baseline.groupby(["gauge", "pass_count"]):
        epoch = {v: k for k, v in LABELS.items()}[count]
        with np.load(ROOT / f"runs/regional_v11/e{epoch}/{gauge}_local.npz") as data:
            assert data["digest"].item() == frozen(epoch).digest().hex()
            y = data["direct"] * (3.6 / float(data["area"]))
        for row in frame.itertuples():
            start = END + 24 * row.from_day
            stop = END + 24 * row.to_day
            value = y[start:stop].sum()
            records.append(
                {
                    "gauge": gauge,
                    "pass_count": count,
                    "from_day": row.from_day,
                    "to_day": row.to_day,
                    "archive_mm": value,
                    "probe_mm": row.reference_mm,
                    "delta_mm": row.reference_mm - value,
                }
            )
    controls = pd.DataFrame(records)
    controls.to_csv(HERE / "weather_control.csv", index=False, float_format="%.10g")
    print("Maximum absolute baseline volume difference", controls.delta_mm.abs().max())
    results.to_csv(HERE / "weather_response.csv", index=False, float_format="%.10g")
    stats = (
        results.groupby(["pass_count", "probe", "from_day", "to_day"])
        .agg(
            gauges=("gauge", "nunique"),
            divides=("divides", "sum"),
            median_rms=("direct_rms_per_sd", "median"),
            maximum_rms=("direct_rms_per_sd", "max"),
            median_local_rms=("local_rms_per_sd", "median"),
            above_one_percent=("direct_rms_per_sd", lambda z: (z > 0.01).sum()),
            median_obs_rms=("direct_rms_per_obs_sd", "median"),
        )
        .reset_index()
    )
    stats.to_csv(HERE / "weather_summary.csv", index=False, float_format="%.10g")
    print(stats[stats.from_day == 365].to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, nargs="+", default=(3, 1, 2))
    parser.add_argument("--gauges", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        run(args.epochs, PILOT if args.pilot else args.gauges)
