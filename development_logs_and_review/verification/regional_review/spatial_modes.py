"""How much of the modeled gauge response comes from distinct spatial modes?

With frozen local runoff x, assign one multiplier 1+u_i to each divide for all
hours. Differentiate projected gauge discharge with respect to each u_i at 0.
Only paired fitting hours contribute to the matrix. This is a restricted local
linearization of training transport, independent of fitted parameter gradients.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from approximation import layers, read
from replay import OUT, PLAN
from scipy.fft import irfft, next_fast_len, rfft

from neuralngen.distributed.travel import RATES

HERE = Path(__file__).resolve().parent
P = slice(744, 24816)


def describe(x):
    gram = x @ x.T
    eig = np.linalg.eigvalsh(gram)[::-1]
    assert eig.max() > 0 and eig.min() > -1e-10 * eig.max()
    share = eig.clip(min=0)
    share /= share.sum()

    def modes(p):
        return int(1 + np.searchsorted(np.cumsum(share), p))

    return {
        "mode_1_pct": 100 * share[0],
        "modes_90": modes(0.90),
        "modes_99": modes(0.99),
        "modes_999": modes(0.999),
        "effective_modes": 1.0 / (share @ share),
        "singular_ge_1pct": int((share >= share[0] * 1.0e-4).sum()),
        "active": int((np.diag(gram) > 0).sum()),
    }


def filtered(z, k, n):
    return irfft(rfft(z, n) * rfft(k, n), n)[:, : z.shape[1]]


def process(g):
    with np.load(OUT / f"e3/{g}_local.npz") as d:
        assert d["gauge"] == g
        x = d["local"][:, : P.stop].astype(float)
        w = d["weights"]
        taps = read(g, d["divide"])
        paired = np.isfinite(d["observed"][P])
    assert len(x) == len(w) and np.min(x) >= 0 and np.max(x) > 0 and paired.any()
    n = next_fast_len(x.shape[-1] + taps.shape[-1] - 1, real=True)
    knots = np.sqrt(np.asarray(RATES[:-1]) * RATES[1:])
    # At a boundary use the lower rate's derivative, consistent with relu.
    k = np.searchsorted(knots, x, side="left")
    local = x * w[:, None]
    jac = sum(
        filtered(np.where(k == j, local, 0), response, n)
        for j, response in enumerate(taps)
    )
    # Verify the full derivative on an independent physical perturbation
    # using the original mass decomposition and a centered finite difference.
    direction = np.linspace(-0.8, 0.8, len(w))

    def forward(shift):
        z = x * (1 + shift * direction[:, None])
        return sum(
            w @ filtered(piece, response, n)
            for piece, response in zip(layers(z, w, "layers"), taps)
        )

    h = 1.0e-7
    finite = ((forward(h) - forward(-h)) / (2 * h))[P][paired]
    expected = (direction @ jac)[P][paired]
    err = np.linalg.norm(finite - expected) / np.linalg.norm(expected)
    assert np.isfinite(err) and err < 1.0e-4
    out = []
    for kind, signal in (("direct", local), ("projected", jac)):
        values = np.ascontiguousarray(signal[:, P][:, paired])
        norms = np.linalg.norm(values, axis=1)
        used = norms > norms.max() * 1.0e-12
        for weighting, d in (
            ("physical", values),
            ("unit", values[used] / norms[used, None]),
        ):
            out.append(
                {
                    "gauge": g,
                    "divides": len(x),
                    "valid": int(paired.sum()),
                    "method": kind,
                    "weighting": weighting,
                    "finite_difference_error": err,
                    **describe(d),
                }
            )
    return out


def main():
    plan = json.loads(PLAN.read_text())
    assert not set(plan["train"]) & set(plan["holdout"])
    rows = []
    for g in plan["train"]:
        info = process(g)
        rows.extend(info)
        print(
            g, info[0]["divides"], info[0]["modes_99"], info[2]["modes_99"], flush=True
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "spatial_modes.csv", index=False, float_format="%.10g")
    print(
        frame.groupby(["method", "weighting"]).agg(
            n=("gauge", "size"),
            first=("mode_1_pct", "median"),
            n90=("modes_90", "median"),
            n99=("modes_99", "median"),
            n999=("modes_999", "median"),
            effective=("effective_modes", "median"),
            rank=("singular_ge_1pct", "median"),
            max_error=("finite_difference_error", "max"),
        )
    )


if __name__ == "__main__":
    main()
