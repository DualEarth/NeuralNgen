"""Measure the expected runoff shift from training-head dropout at fixed weights.

Only the pilot training stations are read. The fixed three-layer convolution is
linear in per-layer depths. Therefore the expected outlet flow can be computed
by averaging each layer at each hour before convolution. This test estimates the
dropout effect on mean volume. Its samples do not estimate the loss variance.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from panels import OUT, PANELS, PLAN, panel_case
from scipy.fft import irfft, next_fast_len, rfft

from neuralngen.distributed.data import new_regional_model
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.travel import layers

HERE = Path(__file__).resolve().parent
RUN = OUT / "pilot_decade_carried_101_14"
PAIRS = 2
BUNDLES = 4


def masks(model, rng, groups):
    """Construct two sets of 40 draws. Each hidden unit drops four times per set.

    The 10 Bernoulli events within each bundle are dependent across draws.
    At any fixed draw, features are masked independently with probability 0.1.
    Default groups redraw independently for each divide and each UTC day.
    """
    d = model.hidden_size
    assert model.network.dropout.p == 0.1
    drop = torch.randint(10, (groups, PAIRS, BUNDLES, 1, d), generator=rng)
    keep = drop != torch.arange(10)[None, None, :, None]
    return keep.reshape(groups, -1, d).float() / 0.9


@torch.no_grad()
def compare(model, study, kernels, rng, weekly):
    state = None
    results = []
    max_err = 0.0
    domain = study.domain
    head = model.network.head
    H = study.validation.stop
    hold = {}

    def capture(module, x):
        hold[0] = x[0]

    # Dropout acts only at the readout and leaves recurrent state unchanged.
    handle = model.network.dropout.register_forward_pre_hook(capture)
    try:
        for start in range(0, H, 168):
            step = slice(start, min(start + 168, H))
            signed, state = model.signed_runoff(
                domain.forcing[:, step], domain.attributes, state
            )
            h = hold.pop(0)
            if weekly:
                a = masks(model, rng, 1)[0] * head.weight
                logits = h @ a.T
            else:
                # One matrix multiply for each 24 h exposure.
                assert h.shape[1] % 24 == 0
                features = h.reshape(-1, 24, model.hidden_size)
                a = masks(model, rng, len(features)) * head.weight
                logits = torch.bmm(features, a.transpose(1, 2)).view(*h.shape[:2], -1)
            draws = (logits + head.bias) * model.output_std + model.output_mean
            draws = draws.unflatten(-1, (PAIRS, BUNDLES * 10))
            discrepancy = (draws.mean(-1) - signed[..., None]).abs().max().item()
            max_err = max(max_err, discrepancy)
            xp = layers(draws.clamp_min(0).double()).mean(-1)
            base = layers(signed.clamp_min(0).double())
            results.append(torch.cat((base[..., None], xp), dim=-1).numpy())
    finally:
        handle.remove()
    x = np.concatenate(results, axis=2)
    assert max_err < 1e-5
    w = upstream_weights([study])[0].numpy()
    n = next_fast_len(H + kernels.shape[2] - 1, real=True)
    # Independent gate branches give two estimates of the same expectation.
    signals = []
    for i in range(PAIRS + 1):
        spectrum = np.zeros(n // 2 + 1, dtype=complex)
        for k in range(len(kernels)):
            spectrum += (
                rfft(x[k, :, :, i], n=n) * rfft(kernels[k].numpy(), n=n) * w[:, None]
            ).sum(axis=0)
        signals.append(irfft(spectrum, n=n)[:H])
    y = study.observed_depth()[0, :H].numpy()
    q = np.stack(signals)
    rows = []
    for role, interval in (("fit", study.train), ("future", study.validation)):
        observed = y[interval]
        finite = np.isfinite(observed)
        obs = observed[finite]
        depths = q[:, interval][:, finite].sum(axis=1)
        bias = (depths / obs.sum() - 1) * 100.0
        rows.append(
            {
                "gauge": study.camels_source["gauge_id"],
                "period": role,
                "pairs": len(obs),
                "observed_mm": obs.sum(),
                "deployed_mm": depths[0],
                "dropout_mm": depths[1:].mean(),
                "deployed_bias_pct": bias[0],
                "dropout_bias_pct": bias[1:].mean(),
                "shift_pt": bias[1:].mean() - bias[0],
                "draw_spread_pt": np.ptp(bias[1:]),
                "max_signed_error_mm_h": max_err,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weekly",
        action="store_true",
        help="Original, less precise masks shared within a gauge for each 168 h block",
    )
    args = parser.parse_args()
    dest = HERE / ("dropout_weekly.csv" if args.weekly else "dropout.csv")
    start = time.monotonic()
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_text())
    saved = json.loads((RUN / "config.json").read_text())
    assert tuple(saved["source"]) == PANELS["pilot"][0]
    assert not set(saved["source"]) & set(plan["holdout"])
    data = [panel_case(plan["train"][g], g, "decade") for g in saved["source"]]
    model = new_regional_model(tuple(s for s, _ in data)).eval().requires_grad_(False)
    screen = pd.read_csv(RUN / "screen.csv", dtype={"gauge": str})
    rows = []
    for n in (14, 10, 7):
        model.load_state_dict(
            torch.load(RUN / f"pass{n}.pt", weights_only=True, map_location="cpu")
        )
        rng = torch.Generator().manual_seed(126)
        for s, taps in data:
            result = compare(model, s, taps, rng, args.weekly)
            for r in result:
                r["pass_count"] = n
                original = screen[
                    (screen.gauge == r["gauge"])
                    & (screen.period == r["period"])
                    & (screen.pass_count == n)
                ]
                assert len(original) == 1
                r["screen_diff_pt"] = r["deployed_bias_pct"] - original.bias.item()
            rows.extend(result)
            fitting = result[0]
            print(
                n,
                fitting["gauge"],
                round(fitting["shift_pt"], 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        frame = pd.DataFrame(rows)
        if n == 7:
            frame.to_csv(dest, index=False, float_format="%.9g")
        print(frame.groupby(["period", "pass_count"]).shift_pt.describe(), flush=True)


if __name__ == "__main__":
    main()
