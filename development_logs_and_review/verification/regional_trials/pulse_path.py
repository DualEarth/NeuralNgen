"""Follow an extreme pre-channel sensitivity at a source training basin.

At Green River 01170100 the short seed-101 pilot showed the largest 90-day
increase from adding 12 mm in the fixed four-date study. Compare that case
over six months using the other seeds, a range of added amounts, and the same
temperature with no later rain. These are selected-case diagnostics only.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from independent import restore
from panels import HERE, OUT, PANELS, panel_case
from pulse_check import advance
from replay import PLAN, log

GAUGE = "01170100"
DATE = "2012-04-01"
ADDED = [0.0, 3.0, 6.0, 12.0, 24.0]
SEEDS = [101, 211, 353]


@torch.no_grad()
def compare(job):
    clock, seed = job
    n = 14 if clock == "decade" else 51
    name = f"pilot_{clock}_carried_{seed}_{n}"
    model = restore(OUT / name / f"pass{n}.pt")
    assert GAUGE in PANELS["pilot"][0]
    s, _ = panel_case(json.loads(PLAN.read_text())["train"][GAUGE], GAUGE, clock)
    d = s.domain
    i = d.times.get_loc(pd.Timestamp(DATE))
    j = s.validation.stop
    assert d.times[j - 1] == pd.Timestamp("2012-09-30 23:00") and j - i == 183 * 24
    a = d.attributes
    w = np.array(d.network.area_km2)
    w = w / w.sum()
    x = d.forcing[0]
    assert x[i : i + 6, 0].sum() == 0.0
    _, state = advance(model, x[:i], a, None)
    ref = tuple(t.clone() for t in state)
    rows = []
    detail = []
    for treatment in ("observed", "no_later_precipitation"):
        original = x[i:j].clone()
        if treatment == "no_later_precipitation":
            original[6:, 0] = 0.0
        for amount in ADDED:
            weather = original.clone()
            weather[:6, 0] += amount / 6.0
            assert abs(float((weather - original).sum()) - amount) < 1e-8
            z, final = advance(model, weather, a, state)
            p = z.numpy().astype(float)
            assert np.isfinite(p).all()
            if not amount:
                baseline = p
                if treatment == "observed":
                    with np.load(OUT / name / f"external{n}/{GAUGE}.npz") as f:
                        assert f["digest"] == model.digest().hex()
                        np.testing.assert_array_equal(
                            f["divides"], d.network.divide_ids
                        )
                        np.testing.assert_allclose(
                            p, f["local"][:, i:j], rtol=1e-6, atol=1e-7
                        )
            diff = (p - baseline).cumsum(axis=1)
            aggregate = w @ diff
            detail.append(
                {
                    "gauge": GAUGE,
                    "history": clock,
                    "seed": seed,
                    "weather": treatment,
                    "addition": amount,
                    "background_mm": float(original[:, 0].sum()),
                    "total_mm": float(w @ p.sum(1)),
                    "last_max_cell": float(final[1].abs().max()),
                    **{
                        f"day_{day}": aggregate[day * 24 - 1]
                        for day in (1, 7, 30, 90, 183)
                    },
                    "largest_local_90": float(diff[:, 2159].max()),
                }
            )
            if amount == 12.0:
                if seed == 101 and treatment == "observed":
                    m = pd.read_csv(HERE / "pulse_pilot.csv", dtype={"gauge": str})
                    line = m[
                        (m.gauge == GAUGE) & (m.date == DATE) & (m.model == clock)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        line.mm_2160h, aggregate[2159], rtol=1e-7, atol=1e-7
                    )
                for day in range(1, 184):
                    stop = day * 24
                    rows.append(
                        {
                            "gauge": GAUGE,
                            "history": clock,
                            "seed": seed,
                            "weather": treatment,
                            "day": day,
                            "precip_mm": float(original[stop - 24 : stop, 0].sum()),
                            "control_mm": float(
                                w @ baseline[:, stop - 24 : stop].sum(1)
                            ),
                            "perturbed_mm": float(w @ p[:, stop - 24 : stop].sum(1)),
                            "difference_mm": aggregate[stop - 1],
                        }
                    )
    for before, after in zip(ref, state, strict=True):
        assert torch.equal(before, after)
    log("finish", clock, seed)
    return detail, rows


def main():
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(
            pool.map(
                compare,
                [(clock, seed) for seed in SEEDS for clock in ("short", "decade")],
            )
        )
    df = pd.DataFrame([row for recs, _ in result for row in recs])
    ep = pd.DataFrame([row for _, recs in result for row in recs])
    assert len(df) == 60 and len(ep) == 2196
    for _, r in ep.groupby(["seed", "history", "weather"]):
        np.testing.assert_allclose(
            (r.perturbed_mm - r.control_mm).cumsum(), r.difference_mm, atol=1.0e-8
        )
    df.to_csv(HERE / "pulse_path.csv", index=False, float_format="%.10g")
    ep.to_csv(HERE / "pulse_days.csv", index=False, float_format="%.10g")
    print(
        df[df.addition == 12][
            ["seed", "history", "weather", "day_7", "day_30", "day_90", "day_183"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
