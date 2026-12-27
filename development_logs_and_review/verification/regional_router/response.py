"""Marginal discharge response to an isolated change of the hour's local inputs.

Use nonnegative epoch 3 runoff in the original fitting chronology.
Each sign of the perturbation gets its own adaptive steps. All future sources
are real inferred e3 runoff and identical for the two signs.
"""

import argparse
import csv
import time

import numpy as np
import torch
from events import HERE, OUT, SOURCE, SaintVenant, forcing, sources


def case(gauge, level, percent):
    return OUT / f"marginal_{gauge}_{level}_{percent}.npz"


@torch.no_grad()
def paired(net, x, percent, warmup=192):
    ch = SaintVenant(net)
    warm = ch(x[:, :warmup]).state
    h = percent / 100
    assert 0 < h < 1
    event = x[:, warmup:]
    total = float(event[:, 0].sum())
    scale = 2 * h * total
    assert event.size(1) == 120

    def sign(s):
        inputs = event.clone()
        inputs[:, 0] *= 1 + s * h
        routed = ch(inputs, warm)
        q = routed.discharge[ch.terminal].sum(0).numpy()
        return q, float(ch.storage(routed.state)), routed.steps

    plus, end_plus, steps_plus = sign(1)
    minus, end_minus, steps_minus = sign(-1)
    taps = (plus - minus) / scale
    retained = (end_plus - end_minus) / (3600 * scale)
    budget = float(taps.sum() + retained - 1)
    assert abs(budget) < 1e-6, budget
    return {
        "steps_plus": steps_plus,
        "steps_minus": steps_minus,
        "retained": retained,
        "budget": budget,
        "taps": taps,
        "plus_m3s": plus,
        "minus_m3s": minus,
        "local_m3s": event.sum(0).numpy(),
        "weights": event[:, 0].numpy() / total,
        "divide": net.divide_ids,
        "before": float(ch.storage(warm)),
    }


def simulate(g, net, level, percent):
    start = time.perf_counter()
    x, index, times, digest = forcing(g, net, level)
    utc = str(times[192])[:19]
    path = case(g, level, percent)
    if path.exists():
        with np.load(path) as d:
            assert str(d["digest"]) == digest and int(d["index"]) == index
        return
    result = paired(net, x, percent)
    taps, retained = result["taps"], result["retained"]
    np.savez(
        path,
        gauge=g,
        level=level,
        percent=percent,
        utc=utc,
        index=index,
        digest=digest,
        **result,
    )
    elapsed = time.perf_counter() - start
    print(
        time.strftime("%H:%M:%S", time.gmtime()),
        g,
        level,
        percent,
        utc,
        f"hour 0-47={taps[:48].sum():.5f} residual={retained:.5f} negative={-taps[taps < 0].sum():.5g} time={elapsed:.1f}s",
        flush=True,
    )


def collect(gauges, levels, percents):
    with (SOURCE / "travel_time.csv").open() as fh:
        kernels = {row["gauge"]: row for row in csv.DictReader(fh)}
    rows = []
    arrays = []
    space = []
    for g in gauges:
        kernel = np.array([float(kernels[g][f"lag_{i}"]) for i in range(48)])
        np.testing.assert_allclose(kernel.sum(), 1.0)
        for level in levels:
            for pct in percents:
                key = case(g, level, pct)
                with np.load(key) as d:
                    taps = d["taps"]
                    retained = float(d["retained"])
                    local = d["local_m3s"]
                    cume = np.cumsum(taps)
                    half = np.flatnonzero(cume >= 0.5)
                    first48 = taps[:48].sum()
                    mass = taps.sum()
                    lag = np.arange(120) @ taps / mass if abs(mass) > 1e-8 else None
                    shared = {
                        "gauge": g,
                        "level": level,
                        "pct": pct,
                        "utc": str(d["utc"]),
                        "index": int(d["index"]),
                    }
                    stats = {
                        **shared,
                        "local0_m3s": local[0],
                        "local_future_mean_m3s": local[1:].mean(),
                        "before_m3": float(d["before"]),
                        "kernel_lag_h": np.arange(48) @ kernel,
                        "kernel_last_tap": kernel[-1],
                        "centroid_0_119_h": lag,
                        "outside_168h_pct": 100
                        * (np.arange(120) @ np.abs(taps))
                        / (168 * np.abs(taps).sum()),
                        "cumulative_half_lag_h": int(half[0]) if len(half) else None,
                        "signal_0_47": first48,
                        "signal_48_119": mass - first48,
                        "retained_120": retained,
                        "negative_mass": -taps[taps < 0].sum(),
                        "budget_error": float(d["budget"]),
                        "l1_with_tail": np.abs(taps - np.pad(kernel, (0, 72))).sum()
                        + abs(retained),
                    }
                    rows.append(stats)
                    arrays.append(
                        {**shared, **{f"tap_{i}": v for i, v in enumerate(taps)}}
                    )
                    for r, w in zip(d["divide"], d["weights"]):
                        space.append({**shared, "divide": str(r), "pulse_fraction": w})
    assert rows
    for name, data in (("marginal", rows), ("responses", arrays), ("weights", space)):
        with (HERE / f"{name}.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+")
    parser.add_argument(
        "--levels", nargs="+", choices=["peak", "typical"], default=["peak", "typical"]
    )
    parser.add_argument("--percent", type=int, nargs="+", default=[10])
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    nets = sources()
    i, n = args.part
    selected = args.gauge or list(nets)
    if args.collect:
        collect(selected, args.levels, args.percent)
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        for level in args.levels:
            for pct in args.percent:
                for g in selected[i::n]:
                    simulate(g, nets[g], level, pct)
