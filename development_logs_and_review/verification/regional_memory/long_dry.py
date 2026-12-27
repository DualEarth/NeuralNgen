"""Explore possible long-lived states of one divide under constant forcing."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
import torch
from dry_check import DRY, gate_stats
from inventory import HERE, LABELS
from regime import VAL, advance, inputs

DAYS = (0, 7, 30, 90, 180, 365, 730, 1825, 3650)


def initial_states(ref):
    """These interventions are diagnostic only. Deployment uses untouched states."""
    h, c = ref
    h0, h1 = h.split(1, dim=1)
    c0, c1 = c.split(1, dim=1)
    zero = torch.zeros_like(h0)
    data = {
        "focus": (h0, c0),
        "neighbor": (h1, c1),
        "zero": (zero, zero),
        "neighbor_h": (h1, c0),
        "neighbor_c": (h0, c1),
        "zero_h": (zero, c0),
        "zero_c": (h0, zero),
    }
    for limit in (1, 10, 100, 1000):
        data[f"bound_c_{limit}"] = (h0, c0.clamp(-limit, limit))
    for f in (0.1, 0.25, 0.5, 0.75, 0.9):
        data[f"blend_{f}"] = (torch.lerp(h0, h1, f), torch.lerp(c0, c1, f))
    return list(data), tuple(torch.cat(z, dim=1) for z in zip(*data.values()))


def probe(epoch):
    model, x, a, _, _, _ = inputs(epoch)
    _, reference = advance(model, x[None, :VAL].expand(2, -1, -1), a)
    names, state = initial_states(reference)
    attrs = a[:1].expand(len(names), 2)
    cumulative = torch.zeros(len(names), dtype=torch.double)
    rows = []
    start = 0
    for day in DAYS:
        stop = day * 24
        if day:
            dry = DRY.expand(len(names), stop - start, 2)
            q, state = advance(model, dry, attrs, state)
            q = q.double()
            cumulative += q.sum(1)
        stats = gate_stats(model, attrs, state)
        # Cross-check the independent, double-precision gate reconstruction
        # against one native LSTM step at the same constant weather.
        _, (_, check) = model(DRY.expand(len(names), 1, 2), attrs, state)
        torch.testing.assert_close(
            stats["cell_max_next"],
            check.double().abs().amax(dim=(0, 2)),
            rtol=1e-5,
            atol=2e-5,
        )
        for i, name in enumerate(names):
            rows.append(
                {
                    "pass_count": LABELS[epoch],
                    "state": name,
                    "day": day,
                    "last_week_mm_h": float(q[i, -168:].mean()) if day else None,
                    "last_week_sd": float(q[i, -168:].std(unbiased=False))
                    if day
                    else None,
                    "cumulative_mm": float(cumulative[i]),
                    **{k: float(v[i]) for k, v in stats.items()},
                }
            )
        start = stop
    result = pd.DataFrame(rows)
    assert np.isfinite(result[result.day > 0].select_dtypes("number").values).all()
    print(
        result.loc[
            (result.day == 3650)
            & result.state.isin(
                ["focus", "neighbor", "zero", "zero_c", "zero_h", "bound_c_10"]
            )
        ]
        .round(6)
        .to_string(index=False),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, nargs="+", default=[3, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        data = pd.concat([probe(e) for e in args.epochs])
    data.to_csv(HERE / "long_dry.csv", index=False, float_format="%.10g")
