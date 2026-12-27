"""Compare the exact projection cancellation to the native signed tangent near equilibrium."""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from pulses import FiniteVolume
from timing_data import HERE, WARM, WORK, read
from zero_signal import TAIL, WIDTH, capacity, perturb


def linear(weights, increment, kernels):
    # Local depths to area-weighted outlet depth. The impulse series represent
    # dQ_out/dQ_in for a unit discharge disturbance at each source reach.
    q = sum(w * np.convolve(x, h) for w, x, h in zip(weights, increment, kernels))
    return q[: increment.shape[1]]


def main():
    torch.set_num_threads(1)
    start = monotonic()
    rows = []
    for c in read("replicated"):
        g = c.gauge
        baseline = np.full((len(c.network), WARM + WIDTH + TAIL), 0.1)
        limits = capacity(baseline, c.weights, np.array([WARM]))[:, 0]
        delta, _, _ = perturb(c, baseline, WARM, limits)
        x = baseline[:, WARM:]
        d = delta[:, WARM:]
        with np.load(WORK / f"tangents/0.1/{g}.npz") as saved:
            assert saved["gauge"].item() == g and saved["rate"].item() == 0.1
            np.testing.assert_array_equal(saved["divide"], c.network.divide_ids)
            recorded_error = float(saved["warm_error"])
            raw = saved["grad"]
            positive = raw.clip(0)
            np.testing.assert_array_equal(
                positive / positive.sum(1, keepdims=True), c.taps[1]
            )
        slope = linear(c.weights, d, raw)
        cancel = linear(c.weights, d, c.taps[1])
        assert np.abs(cancel).max() < 1e-12
        for proposal in (1.0, 0.995):
            solver = FiniteVolume(c, proposal_factor=proposal)
            q, states = solver.segment(baseline[:, :WARM], np.zeros((2, solver.cells)))
            error = np.max(abs(q[-72:] - 0.1))
            # Two source networks settle to small periodic residuals. Require
            # consistency with the archived normalized warm-up tolerance.
            assert error < 1.0e-4
            if proposal == 1.0:
                assert error <= 0.1 * recorded_error + 1e-10 and recorded_error < 1e-3
            scale = c.direct(abs(d)).sum()
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                high, _ = solver.segment(x + fraction * d, states[-1])
                high_steps = solver.last_steps
                low, _ = solver.segment(x - fraction * d, states[-1])
                diff = (high - low) / (2 * fraction)
                rows.append(
                    {
                        "gauge": g,
                        "proposal_factor": proposal,
                        "step_count_disagreement_hours": np.count_nonzero(
                            high_steps != solver.last_steps
                        ),
                        "fraction": fraction,
                        "max_local_mm_h": 2 * fraction * np.max(abs(d)),
                        "equilibrium_error_mm_h": error,
                        "max_negative_mass": abs(raw.clip(max=0)).sum(1).max(),
                        "projected_relative_l1": abs(cancel).sum() / scale,
                        "raw_relative_l1": abs(slope).sum() / scale,
                        "nonlinear_relative_l1": abs(diff).sum() / scale,
                        "residual_relative_l1": abs(diff - slope).sum() / scale,
                        "max_balance_m3": solver.max_balance,
                    }
                )
        print(g, round(monotonic() - start, 1), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "conservative_steady.csv", index=False, float_format="%.12g")
    print(
        table.groupby(["proposal_factor", "fraction"])[
            [
                "max_local_mm_h",
                "raw_relative_l1",
                "nonlinear_relative_l1",
                "residual_relative_l1",
            ]
        ]
        .median()
        .to_string()
    )


if __name__ == "__main__":
    main()
