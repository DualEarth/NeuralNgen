"""Separate watershed-wide runoff from within-basin variation on synthetic data.

A spatially uniform prediction with the correct total at each hour defines an
oracle benchmark. It uses local teacher outputs in diagnostics only. Comparing
individual generated rates with the area mean of the candidate itself holds its
integrated runoff fixed and isolates the effect of assigning distinct rates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from panels import OUT, PANELS, PLAN, panel_case
from spatial_rain import spatial_study
from teacher import rainfall_runoff

from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent
DATA = OUT / "synthetic"


def paired(y, x):
    assert y.shape == x.shape
    err = np.mean((y - x) ** 2, axis=1)
    var = np.var(y, axis=1)
    assert var.min() > 0 and y.mean(1).min() > 0
    nse = 1 - err / var
    bias = 100 * (x.sum(1) / y.sum(1) - 1)
    return nse, bias


def metrics(y, x, w):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    assert y.shape == x.shape and y.shape[0] == len(w)
    assert y.min() >= 0 and x.min() >= 0
    assert w.min() > 0 and abs(w.sum() - 1.0) < 1e-12
    ym, xm = w @ y, w @ x
    yc, xc = y - ym, x - xm

    # Each anomaly is relative to that same hour's area-weighted mean.
    # The weighted cross term vanishes identically at each hour.
    def energy(z):
        return float(w @ np.sum(z * z, axis=1))

    spatial = energy(yc)
    residual = energy(xc - yc)
    power = energy(xc)
    den = energy(y - y.mean(axis=1, keepdims=True))
    mean_residual = float(np.square(xm - ym).sum())
    np.testing.assert_allclose(
        energy(x - y), mean_residual + residual, rtol=1e-11, atol=1e-15
    )
    assert den > 0 and spatial > 0
    nse, bias = paired(y, x)
    flat_nse, flat_bias = paired(y, np.broadcast_to(xm, y.shape))
    ratio = np.sqrt(power / spatial)
    cosine = (
        float(w @ np.sum(xc * yc, axis=1)) / np.sqrt(spatial * power)
        if ratio > 1e-10
        else np.nan
    )
    score = 1 - residual / spatial
    np.testing.assert_allclose(
        energy(x - y) - energy(xm - y), -score * spatial, atol=1e-12
    )
    return (
        {
            "divides": len(w),
            "hours": y.shape[1],
            "mean_depth_nse": 1 - mean_residual / np.square(ym - ym.mean()).sum(),
            "median_local_nse": np.median(nse),
            "median_local_abs_bias_pct": np.median(abs(bias)),
            "passed": int(((nse >= 0.5) & (abs(bias) <= 25)).sum()),
            "flat_median_local_nse": np.median(flat_nse),
            "flat_median_local_abs_bias_pct": np.median(abs(flat_bias)),
            "flat_passed": int(((flat_nse >= 0.5) & (abs(flat_bias) <= 25)).sum()),
            "anomaly_energy_pct": 100.0 * spatial / den,
            "anomaly_skill": score,
            "anomaly_amplitude": ratio,
            "anomaly_cosine": cosine,
            "weighted_sse": energy(x - y),
            "weighted_flat_sse": energy(xm - y),
            "weighted_anomaly_sse": residual,
        },
        nse,
        bias,
        flat_nse,
        flat_bias,
    )


@torch.no_grad()
def predict(study, model):
    chunks, state = [], None
    for cut in (slice(0, study.train.stop), study.validation):
        for k in range(cut.start, cut.stop, 504):
            q, state = model(
                study.domain.forcing[:, k : min(cut.stop, k + 504)],
                study.domain.attributes,
                state,
            )
            chunks.append(q.double().numpy())
    return np.concatenate(chunks, axis=1)


def records(studies):
    for g, s in studies.items():
        net = s.domain.network
        w = np.array(net.area_km2, dtype=float, copy=True)
        w /= w.sum()
        with np.load(DATA / f"{g}_teacher.npz") as truth:
            np.testing.assert_array_equal(truth["divide"], net.divide_ids)
            y = truth["q"].astype(float)
        assert y.shape == (len(w), s.validation.stop)
        yield g, s, w, y, (("fit", s.train), ("future", s.validation))
        for k in (40, 80):
            variant = spatial_study(s, k / 100.0, validation_only=True)
            d = variant.domain
            z, _, _ = rainfall_runoff(
                d.forcing[:, : s.validation.stop].numpy(), d.attributes.numpy()
            )
            np.testing.assert_allclose(
                z[:, : s.train.stop], y[:, : s.train.stop], rtol=1.0e-12, atol=1.0e-12
            )
            yield g, variant, w, z, ((f"contrast_{k}", s.validation),)


def evaluate(cases, name, results, local, weights=None):
    learner = None
    if weights is not None:
        state = torch.load(weights, weights_only=True, map_location="cpu")
        learner = OWPLSTM(
            state["input_mean"],
            state["input_std"],
            state["output_mean"],
            state["output_std"],
        )
        learner.load_state_dict(state)
        learner.eval().requires_grad_(False)
    for g, s, w, y, periods in cases:
        net = s.domain.network
        x = (
            predict(s, learner)
            if learner is not None
            else np.broadcast_to(w @ y, y.shape)
        )
        for role, cut in periods:
            info = {"method": name, "gauge": g, "period": role}
            m, nse, bias, flat_nse, flat_bias = metrics(y[:, cut], x[:, cut], w)
            results.append({**info, **m})
            for div, a, b, c, d in zip(net.divide_ids, nse, bias, flat_nse, flat_bias):
                local.append(
                    {
                        **info,
                        "divide": div,
                        "nse": a,
                        "bias_pct": b,
                        "flat_nse": c,
                        "flat_bias_pct": d,
                    }
                )


def check():
    y = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    w = np.array([0.25, 0.75])
    mu = w @ y
    # Multiplying the true spatial pattern by s gives 1-(s-1)^2, regardless
    # of an additive, watershed-wide prediction error.
    for scale in (-1, 0, 0.5, 1, 2):
        x = 10 + mu + (y - mu) * scale
        m, *_ = metrics(y, x, w)
        np.testing.assert_allclose(m["anomaly_skill"], 1 - (scale - 1) ** 2)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--saved",
        action="store_true",
        help="Require both final synthetic candidate state dictionaries",
    )
    args.add_argument("--seed", type=int, default=101)
    args.add_argument("--passes", type=int, default=100)
    opts = args.parse_args()
    torch.set_num_threads(1)
    check()
    plan = json.loads(PLAN.read_text())
    ids = PANELS["pilot"][0]
    assert not set(ids) & plan["holdout"].keys()
    studies = {g: panel_case(plan["train"][g], g, "year")[0] for g in ids}
    rows = []
    local = []
    cases = list(records(studies))
    evaluate(cases, "area_mean_oracle", rows, local)
    name = "oracle"
    if opts.saved:
        name = f"anomaly_{opts.seed}_{opts.passes}"
        for kind in ("identity", "layers"):
            path = DATA / f"{kind}_{opts.seed}_{opts.passes}.pt"
            evaluate(cases, kind, rows, local, path)
    frame = pd.DataFrame(rows)
    detail = pd.DataFrame(local)
    frame.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g")
    detail.to_csv(HERE / f"{name}_local.csv", index=False, float_format="%.10g")
    print(
        frame.groupby(["period", "method"])
        .agg(
            gauges=("gauge", "size"),
            mmean=("mean_depth_nse", "median"),
            amp=("anomaly_amplitude", "median"),
            skill=("anomaly_skill", "median"),
            win=("anomaly_skill", lambda z: (z > 1.0e-10).sum()),
            passed=("passed", "sum"),
            flat_passed=("flat_passed", "sum"),
        )
        .to_string()
    )
    print(
        detail.groupby(["period", "method"])
        .agg(
            divides=("divide", "size"),
            med=("nse", "median"),
            flat=("flat_nse", "median"),
            med_bias=("bias_pct", lambda z: z.abs().median()),
            win=(
                "nse",
                lambda z: (z > detail.loc[z.index, "flat_nse"] + 1.0e-10).sum(),
            ),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
