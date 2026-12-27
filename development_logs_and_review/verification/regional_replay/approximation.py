"""Compare channel approximations with simulation and independent pulse experiments.

The reference here is a hydraulic solver fed by identical local runoff.
No discharge observations enter the approximations or the error statistics.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from diagnose import CHECKS, HERE, PERIODS, SCRATCH, VERSION, lag
from scipy.fft import irfft, next_fast_len, rfft

ROUTER = SCRATCH.parent / "regional_router"
RATES = (0.01, 0.1, 1.0)
MULTI = ("layers", "basin", "smooth", "linear")
METHODS = ("immediate", "v10", "slow", "steady", "fast", *MULTI)


def read(g, divide):
    records = []
    for rate in RATES:
        with np.load(SCRATCH / f"tangents/{rate:g}/{g}.npz") as data:
            np.testing.assert_array_equal(data["divide"], divide)
            p = data["grad"].clip(0)
            assert np.isfinite(p).all() and p.sum(1).min() > 0
            records.append(p / p.sum(1, keepdims=True))
    return np.stack(records)


def old_filters():
    table = pd.read_csv(VERSION / "travel_time.csv", dtype={"gauge": str}).set_index(
        "gauge"
    )
    return {
        g: row.to_numpy(dtype=float)
        for g, row in table.filter(regex="^lag_").iterrows()
    }


def layers(x, a, method):
    # The derivative of a stage-integrated response is the incremental
    # response at that stage. Each layer carries only its increment of water.
    bounds = np.sqrt(np.array(RATES[:-1]) * RATES[1:])
    if method == "layers":
        lo = x.clip(max=bounds[0])
        lo_mid = x.clip(max=bounds[1])
        return lo, lo_mid - lo, x - lo_mid
    if method == "linear":
        # Piecewise-linear interpolation in log(rate) of runoff fractions.
        idx = np.clip(np.log10(x.clip(min=0.01)) + 1, -1, 1)
        return x * (-idx).clip(0), x * (1 - abs(idx)), x * idx.clip(0)
    if method == "smooth":
        # Smooth approximation to min(x,b), keeping all partial derivatives nonnegative.
        lo = x * bounds[0] / (x + bounds[0])
        lo_mid = x * bounds[1] / (x + bounds[1])
        return lo, lo_mid - lo, x - lo_mid
    if method == "basin":
        m = (a @ x).clip(min=1e-12)
        lo = np.minimum(1, bounds[0] / m)
        lo_mid = np.minimum(1, bounds[1] / m)
        return x * lo, x * (lo_mid - lo), x * (1 - lo_mid)
    raise ValueError(method)


def project(x, a, taps, old):
    yield "immediate", a @ x
    yield "v10", np.convolve(a @ x, old)[: x.shape[-1]]
    n = next_fast_len(x.shape[-1] + taps.shape[-1] - 1, real=True)

    def filtered(y, k):
        # Sum only after weighting each divide by area and its own transfer.
        spectrum = np.zeros(n // 2 + 1, dtype=complex)
        for first in range(0, len(a), 32):
            sl = slice(first, first + 32)
            spectrum += (rfft(y[sl], n) * rfft(k[sl], n) * a[sl, None]).sum(0)
        return irfft(spectrum, n)[: x.shape[-1]]

    for name, t in zip(("slow", "steady", "fast"), taps):
        yield name, filtered(x, t)
    for method in MULTI:
        yield method, sum(filtered(y, t) for y, t in zip(layers(x, a, method), taps))


def error(ref, approx):
    residual = approx - ref
    return {
        "nse": 1 - np.mean(residual**2) / np.var(ref),
        "relative_mae": np.abs(residual).sum() / ref.sum(),
        "relative_rmse": np.sqrt(residual @ residual / (ref @ ref)),
        "lag": lag(ref, approx)[0],
        "peak_ratio": approx.max() / ref.max(),
    }


def pulse_response(g, taps, kernel, data, kind):
    path = ROUTER / f"marginal_{g}_{kind}_10.npz"
    if not path.is_file():
        return []
    with np.load(path) as d:
        np.testing.assert_array_equal(d["divide"], data["divide"])
        assert d["digest"] == data["digest"]
        idx = int(d["index"])
        x = data["local"][:, idx : idx + 1].astype(float)
        a = data["weights"]
        expected = d["taps"]
        n = len(expected)
        den = 0.2 * float(a @ x[:, 0])
        trials = {"v10": np.pad(kernel, (0, n - len(kernel)))}
        for name, t in zip(("slow", "steady", "fast"), taps):
            trials[name] = d["weights"] @ t[:, :n]
        for method in MULTI:
            pos = layers(x * 1.1, a, method)
            neg = layers(x * 0.9, a, method)
            trials[method] = sum(
                (a * ((p - m)[:, 0] / den)) @ t[:, :n]
                for p, m, t in zip(pos, neg, taps)
            )
        return [
            {
                "gauge": g,
                "event": kind,
                "method": name,
                "signal_mm_h": den / 0.2,
                "relative_rmse": np.linalg.norm(expected - q)
                / np.linalg.norm(expected),
                "l1": np.abs(expected - q).sum(),
                "cosine": (expected @ q)
                / (np.linalg.norm(expected) * np.linalg.norm(q)),
                "abs_peak_error_h": abs(q.argmax() - expected.argmax()),
                "area_48h_error": q[:48].sum() - expected[:48].sum(),
            }
            for name, q in trials.items()
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--events-only", action="store_true")
    args = parser.parse_args()
    folder = SCRATCH if args.partial else HERE
    old = old_filters()
    pulses, rows = [], []
    for g, k in old.items():
        if args.partial and not all(
            (SCRATCH / f"tangents/{r:g}/{g}.npz").exists() for r in RATES
        ):
            continue
        with np.load(SCRATCH / f"e3/{g}_local.npz") as data:
            taps = read(g, data["divide"])
            for kind in ("peak", "typical"):
                pulses.extend(pulse_response(g, taps, k, data, kind))
        if args.events_only:
            continue
        for e, count in CHECKS.items():
            path = SCRATCH / f"e{e}/{g}.npz"
            if not path.is_file() and args.partial:
                continue
            with np.load(SCRATCH / f"e{e}/{g}_reference.npz") as data, np.load(
                path
            ) as full:
                assert (
                    data["digest"] == full["digest"]
                    and data["signature"] == full["signature"]
                )
                q = full["q"] * 3.6 / float(data["area"])
                for m, approx in project(
                    data["local"].astype(float), data["weights"], taps, k
                ):
                    for p, cut in PERIODS.items():
                        rows.append(
                            {
                                "gauge": g,
                                "pass_count": count,
                                "method": m,
                                "period": p,
                                **error(q[cut], approx[cut]),
                            }
                        )
    if pulses:
        frame = pd.DataFrame(pulses)
        if not args.partial:
            assert len(frame) == 41 * 2 * (len(METHODS) - 1)
        frame.to_csv(folder / "tangent_pulse.csv", index=False, float_format="%.9g")
        print(
            frame.groupby(["event", "method"])
            .agg(
                gauges=("gauge", "size"),
                med_rrmse=("relative_rmse", "median"),
                med_l1=("l1", "median"),
                med_cos=("cosine", "median"),
                med_peak_h=("abs_peak_error_h", "median"),
                low_cos=("cosine", lambda x: (x < 0.5).sum()),
            )
            .round(3)
            .to_string()
        )
    if rows:
        df = pd.DataFrame(rows)
        if not args.partial:
            assert len(df) == 41 * 6 * len(METHODS)
        df.to_csv(folder / "approximation.csv", index=False, float_format="%.9g")
        print(
            df.groupby(["pass_count", "period", "method"])
            .agg(
                gauges=("gauge", "size"),
                nse=("nse", "median"),
                low_nse=("nse", lambda x: (x < 0.85).sum()),
                p10=("nse", lambda x: x.quantile(0.1)),
                med_nmae=("relative_mae", "median"),
                med_lag=("lag", "median"),
            )
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()
