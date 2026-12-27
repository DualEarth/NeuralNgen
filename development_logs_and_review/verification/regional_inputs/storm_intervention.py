"""Separate forcing amount, within-event pattern and antecedent state for two events."""

import numpy as np
import pandas as pd
import torch
from decompose import REPLAY
from rain_sensitivity import BOUNDARY, runoff
from source_data import CLOCK, RUN, TMP, series, table, write

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import _chunks

GAUGES = ("02297310", "02472000")
WINDOW = 14 * 24


def event(gauge):
    record = (
        table("daily_weather.csv").query("period=='validation' & gauge==@gauge").iloc[0]
    )
    boundary = CLOCK.get_loc(
        pd.Timestamp(record.peak_14d_end_day) + pd.Timedelta(days=1)
    )
    return boundary - WINDOW, boundary + WINDOW


def changes(x, other):
    p = x[:, 0].numpy()
    totals = other[:WINDOW].sum() / p[:WINDOW].sum()
    standard = p.copy()
    # All counterfactuals use the original temperature at the original hour.
    yield "original", standard, False
    yield "changed_total", np.r_[p[:WINDOW] * totals, p[WINDOW:]], False
    yield "changed_pattern", np.r_[other[:WINDOW] / totals, p[WINDOW:]], False
    yield "changed_storm", np.r_[other[:WINDOW], p[WINDOW:]], False
    yield "changed_history", standard, True
    yield "changed_history_and_storm", np.r_[other[:WINDOW], p[WINDOW:]], True
    yield "changed_all", other, True


def advance(model, x, a, state=None):
    for cut in _chunks(0, len(x)):
        _, state = model(x[cut].expand(len(a), -1, -1), a, state)
    return state


@torch.no_grad()
def simulate(gauge, model):
    start, end = event(gauge)
    assert BOUNDARY + 720 < start < end < len(CLOCK)
    with np.load(REPLAY / f"e3/{gauge}_local.npz") as src:
        assert src["digest"].item() == model.digest().hex()
        assert src["gauge"].item() == gauge
        x = torch.from_numpy(src["weather"])
        attrs = torch.from_numpy(src["attributes"])
        w = torch.from_numpy(src["weights"])
        reference = src["direct"][start:end] * 3.6 / src["area"].item()
    with np.load(TMP / f"{gauge}_references.npz") as src:
        alternate = src["other"]
    df = series(gauge)
    assert np.isfinite(alternate[BOUNDARY:end]).all()
    original = x[BOUNDARY:start]
    earlier = original.clone()
    earlier[:, 0] = torch.from_numpy(alternate[BOUNDARY:start])
    initial = advance(model, x[:BOUNDARY], attrs)
    states = [advance(model, prefix, attrs, initial) for prefix in (original, earlier)]
    y = df.depth.to_numpy()[start:end]
    valid = np.isfinite(y)
    rows = []
    for name, rain, switched in changes(x[start:end], alternate[start:end]):
        sequence = x[start:end].clone()
        sequence[:, 0] = torch.from_numpy(rain)
        q = runoff(model, sequence, attrs, states[switched], w)
        if name == "original":
            # Starting a separate block at the storm onset may change fp32 rounding.
            np.testing.assert_allclose(q, reference, atol=1e-6, rtol=1e-6)
        past = (earlier if switched else original)[-720:, 0]
        rows.append(
            {
                "gauge": gauge,
                "scenario": name,
                "start": CLOCK[start],
                "rain_end_exclusive": CLOCK[start + WINDOW],
                "stop_exclusive": CLOCK[end],
                "prior_30d_mm": past.sum().item(),
                "storm_mm": rain[:WINDOW].sum(),
                "following_14d_mm": rain[WINDOW:].sum(),
                "valid_hours": valid.sum(),
                "observed_valid_mm": y[valid].sum(),
                "simulated_valid_mm": q[valid].sum(),
                "simulated_total_mm": q.sum(),
                "simulated_peak_mmh": q.max(),
                "peak_time": CLOCK[start + q.argmax()],
                "rmse_valid_mmh": np.sqrt(np.mean((q[valid] - y[valid]) ** 2)),
            }
        )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = (
        OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    trials = []
    for station in GAUGES:
        trials.extend(simulate(station, model))
        print(pd.DataFrame(trials[-7:]).round(4).to_string(index=False), flush=True)
    write(trials, "storm_intervention.csv")
