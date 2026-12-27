"""Separate the errors visible to sorted flows and to a weekly FDC penalty."""

import numpy as np
import pandas as pd
import torch
from fit_fdc import WORK, fdc_by_station
from hydraulic_score import PLAN_DATA
from panels import panel_case
from replay_fdc import SOURCE
from summarize_fdc import ARMS, SEEDS, study, write

from neuralngen.distributed.training import _training_windows


def split(y, q, row):
    use = np.isfinite(y)
    assert use.sum() == row.valid and np.isfinite(q).all()
    x, z = q[use], y[use]
    mse = np.square(x - z).mean()
    minimum = np.square(np.sort(x) - np.sort(z)).mean()
    np.testing.assert_allclose(1 - mse / z.var(), row.nse, rtol=1e-8, atol=1e-8)
    assert 0 <= minimum <= mse + 1e-12
    # One balance of 167/168 h windows for each assessment period, with
    # identical production fitting cuts. Use only paired observations.
    cuts = _training_windows(slice(0, len(y)))

    def pack(v):
        out = np.full((len(cuts), 168), np.nan)
        for i, c in enumerate(cuts):
            out[i, : len(v[c])] = v[c]
        return torch.as_tensor(out)

    a, b = pack(q), pack(y)
    n = b.isfinite().sum(1)
    divergences = fdc_by_station(a, b)[:, 0]
    weekly = (divergences * n).sum().item() / n.sum().item()
    assert weekly + 1e-11 >= row.fdc_mm_h
    return {
        "arm": row.arm,
        "seed": row.seed,
        "gauge": row.gauge,
        "period": row.period,
        "step": row.step,
        "selected": row.selected,
        "valid": len(z),
        "nse": row.nse,
        "sorted_nse": 1 - minimum / z.var(),
        "sorted_error_pct": 100 * minimum / mse,
        "fdc_mm_h": row.fdc_mm_h,
        "weekly_mm_h": weekly,
        "pooled_pct_of_weekly": 100 * row.fdc_mm_h / weekly,
    }


def run(d):
    rows = []
    for station, group in d.drop_duplicates(
        ["seed", "arm", "step", "gauge", "period"]
    ).groupby("gauge"):
        assert station in PLAN_DATA["train"] and station not in PLAN_DATA["holdout"]
        case, _ = panel_case(
            PLAN_DATA["train"][station],
            station,
            "decade" if station in SOURCE else "short",
        )
        scale = 3.6 / sum(case.domain.network.area_km2)
        for row in group.itertuples():
            cut = case.train if row.period == "fit" else case.validation
            y = case.observed[0, cut].numpy() * scale
            with np.load(WORK / "flows" / row.digest / f"{station}_0.npz") as stored:
                q = stored["q"][cut] * scale
            rows.append(split(y, q, row))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    d = pd.concat([study(a, s)[0] for s in SEEDS for a in ARMS], ignore_index=True)
    z = run(d)
    write(z, "decomposition")
    assert z.selected.sum() == (8 + 8 + 4) * len(SEEDS) * len(ARMS)
    print(
        z[z.selected]
        .groupby(["period", "arm"])[
            ["nse", "sorted_nse", "sorted_error_pct", "pooled_pct_of_weekly"]
        ]
        .median()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
