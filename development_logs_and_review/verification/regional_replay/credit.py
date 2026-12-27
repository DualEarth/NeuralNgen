"""Compare gauge-loss derivatives for frozen peak windows through the channel and the LSTM.

The hydraulic initial state is fixed at the beginning of the selected 120 h.
Thus each derivative refers to new local inputs in those hours. The recurrent
state is warmed using all earlier weather, then treated as a fixed boundary.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from approximation import ROUTER, old_filters, read
from diagnose import HERE, SCRATCH
from replay import log, model_for

from neuralngen.distributed.training import _chunks
from neuralngen.distributed.travel import TravelProjection


def cosine(x, y):
    return (
        float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y)))
        if np.any(x) and np.any(y)
        else np.nan
    )


def credit(x, y, truth, area):
    signal = np.abs(truth) * area[:, None]
    loss_direction = signal.sum()
    assert loss_direction > 0.0
    return {
        "cosine": cosine(x, truth),
        "depth_cosine": cosine(x * area[:, None], truth * area[:, None]),
        "relative_l2": np.linalg.norm(x - truth) / np.linalg.norm(truth),
        "first_cosine": cosine(x[:, 0], truth[:, 0]),
        "first_conflict": (truth[:, 0] > 0).any() and (truth[:, 0] < 0).any(),
        "first_signal_agreement": (signal[:, 0] * (x[:, 0] * truth[:, 0] > 0)).sum()
        / signal[:, 0].sum(),
        "all_signal_agreement": (signal * (x * truth > 0)).sum() / loss_direction,
        "all_sign_agreement": (x * truth > 0).mean(),
        "lstm_cosine": cosine(y[0], y[1]),
        "lstm_relative_l2": np.linalg.norm(y[0] - y[1]) / np.linalg.norm(y[1]),
    }


def local_graph(d, t):
    model = model_for(3).requires_grad_(True)
    attr = torch.from_numpy(d["attributes"])
    weather = torch.from_numpy(d["weather"]).expand(len(attr), -1, -1)
    state = None
    with torch.no_grad():
        for cut in _chunks(0, t):
            _, state = model(weather[:, cut], attr, state)
    pred, _ = model(weather[:, t : t + 120], attr, state)
    diff = float(
        (pred.detach() - torch.from_numpy(d["local"][:, t : t + 120])).abs().max()
    )

    def grad(derivative):
        back = torch.from_numpy(derivative).to(pred.dtype)
        result = torch.autograd.grad(
            pred, tuple(model.parameters()), back, retain_graph=True
        )
        return torch.cat([r.flatten() for r in result]).double().numpy()

    return grad, diff


def compute(g):
    path = SCRATCH / f"credit/{g}.csv"
    if path.is_file():
        return pd.read_csv(path, dtype={"gauge": str})
    with np.load(SCRATCH / f"e3/{g}_local.npz") as d, np.load(
        ROUTER / f"gradient_{g}_peak.npz"
    ) as truth:
        np.testing.assert_array_equal(d["divide"], truth["divide"])
        t = int(truth["index"])
        assert t >= 936 and t + 120 <= 24816
        local_grad, difference = local_graph(d, t)
        reference = truth["grad"]
        area = d["weights"] * float(d["area"]) / 3.6
        w = torch.from_numpy(d["weights"])[None]
        a = torch.from_numpy(area[:, None])
        y = torch.from_numpy(truth["observed"])
        residual = torch.from_numpy(truth["q"]) - y
        true_weights = local_grad(reference * area[:, None])
        depth = torch.from_numpy(d["local"][:, t - 192 : t + 120]).double()
        depth = torch.nn.functional.pad(depth, (336 - 192, 0))
        depth.requires_grad_()
        direct = (a * depth).sum(0)
        v10 = torch.from_numpy(old_filters()[g])
        taps = torch.from_numpy(read(g, d["divide"]))
        methods = {
            "immediate": direct[-120:],
            "v10": (direct.unfold(0, 48, 1) @ v10.flip(0))[-120:],
        }
        for name, k in [("steady", taps[1:2].expand_as(taps)), ("layers", taps)]:
            methods[name] = (
                TravelProjection(w, k, 120)(depth, 120)[0] * float(d["area"]) / 3.6
            )
        rows = []
        for name, q in methods.items():
            e = q.detach() - y
            for objective, r in [("solver_residual", residual), ("own_residual", e)]:
                (dq,) = torch.autograd.grad(q, depth, r, retain_graph=True)
                estimate = dq[:, -120:].numpy() / area[:, None]
                gradient = local_grad(estimate * area[:, None])
                diagnostics = credit(
                    estimate, (gradient, true_weights), reference, area
                )
                rows.append(
                    {
                        "gauge": g,
                        "divides": len(w[0]),
                        "method": name,
                        "objective": objective,
                        "prediction_diff_mm_h": difference,
                        "sim_rmse_m3s": float((e - residual).square().mean().sqrt()),
                        **diagnostics,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    log("derivatives", g, round(difference, 8))
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    opts = p.parse_args()
    torch.set_num_threads(1)
    (SCRATCH / "credit").mkdir(exist_ok=True)
    cases = sorted(f.name.split("_")[1] for f in ROUTER.glob("gradient_*_peak.npz"))
    if not opts.partial:
        assert len(cases) == 35
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        result = pd.concat(list(pool.map(compute, cases)), ignore_index=True)
    print(
        result.groupby(["objective", "method"])
        .agg(
            n=("gauge", "size"),
            cos=("cosine", "median"),
            area=("depth_cosine", "median"),
            signs=("all_signal_agreement", "median"),
            first=("first_signal_agreement", "median"),
            weights=("lstm_cosine", "median"),
            opposing=("lstm_cosine", lambda s: (s < 0).sum()),
            mag=("lstm_relative_l2", "median"),
        )
        .round(4)
        .to_string()
    )
    print("max difference", result.prediction_diff_mm_h.max())
    if not opts.partial:
        result.to_csv(HERE / "credit.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
