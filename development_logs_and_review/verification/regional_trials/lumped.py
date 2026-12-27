"""Equal-update lumped OWP controls for both panels and historical lengths.

The lumped LSTM takes one area-averaged terrain vector per source basin.
Compare its direct gauge depth against distributed nonlinear channel output.
Use each trial's fixed final pass independently of validation scores.
"""

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import PLAN_DATA
from independent import restore
from panels import HERE, OUT, PANELS, panel_case
from replay import log

from neuralngen.distributed import training as tr
from neuralngen.distributed.optimization import upstream_weights


@torch.no_grad()
def replay(folder, panel, clock, step):
    """Match the distributed endpoint clocks and use frozen CPU inference."""
    model = restore(folder / f"pass{step}.pt")
    rows = []
    for probe, ids in enumerate(PANELS[panel]):
        history = "short" if probe else clock
        studies = [panel_case(PLAN_DATA["train"][g], g, history)[0] for g in ids]
        first = studies[0]
        terrain = upstream_weights(studies) @ torch.cat(
            [s.domain.attributes for s in studies]
        )
        weather = torch.cat([s.domain.forcing[:1] for s in studies])
        state, sections = None, []
        for a, b in [
            (0, first.train.stop),
            (first.validation.start, first.validation.stop),
        ]:
            for span in tr._chunks(a, b):
                result, state = model(weather[:, span], terrain, state)
                sections.append(result)
        predicted = torch.cat(sections, 1).double().numpy()
        periods = (
            {"probe": first.validation}
            if probe
            else {"fit": first.train, "future": first.validation}
        )
        for g, s, q in zip(ids, studies, predicted, strict=True):
            assert first.domain.times.equals(s.domain.times)
            for label, cut in periods.items():
                y = s.observed[0, cut].numpy()
                stats = score(y, q[cut] * s.gauges[0].area_km2 / 3.6)
                rows.append(
                    {
                        "period": label,
                        "gauge": g,
                        "valid": stats["valid"],
                        "nse": stats["nse"],
                        "bias": stats["bias_pct"],
                        "passed": bool(stats["passed"]),
                        "first_hour": s.domain.times[0],
                        "mean_obs": stats["mean_obs"],
                        "max_obs": stats["max_obs"],
                    }
                )
    log("continuous lumped comparison", folder.name)
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    frames = []
    for panel in ["pilot", "confirm"]:
        sv = pd.read_csv(HERE / f"budget_{panel}_gauges.csv", dtype={"gauge": str})
        sv = sv[sv["mode"] == "sv"]
        for (clock, seed), d in sv.groupby(["clock", "seed"]):
            n = 14 if clock == "decade" else 51
            folder = OUT / f"{panel}_{clock}_lumped_{seed}_{n}"
            steps = pd.read_csv(folder / "passes.csv")
            assert d.updates.eq(steps.updates.sum()).all()
            y = replay(folder, panel, clock, n)
            for field in ["mean_obs", "max_obs"]:
                keys = ["period", "gauge"]
                np.testing.assert_allclose(
                    d.set_index(keys)[field].sort_index(),
                    y.set_index(keys)[field].sort_index(),
                    rtol=1e-9,
                    atol=0,
                )
            y = y.drop(columns=["mean_obs", "max_obs"])
            x = d[
                [
                    "panel",
                    "clock",
                    "seed",
                    "period",
                    "gauge",
                    "valid",
                    "updates",
                    "nse",
                    "passed",
                    "bias_pct",
                ]
            ]
            compare = x.rename(columns={"bias_pct": "bias"}).merge(
                y,
                on=["period", "gauge", "valid"],
                validate="one_to_one",
                suffixes=("_distributed", "_lumped"),
            )
            assert len(compare) == len(x) == len(y)
            frames.append(compare)
    table = pd.concat(frames, ignore_index=True)
    table["change_nse"] = table.nse_distributed - table.nse_lumped
    table["change_abs_bias"] = table.bias_distributed.abs() - table.bias_lumped.abs()
    table.to_csv(HERE / "lumped_pairs.csv", index=False, float_format="%.10g")
    result = table.groupby(["panel", "clock", "period"]).agg(
        gauges=("gauge", "nunique"),
        pairs=("gauge", "size"),
        passed_distributed=("passed_distributed", "sum"),
        passed_lumped=("passed_lumped", "sum"),
        median_distributed=("nse_distributed", "median"),
        median_lumped=("nse_lumped", "median"),
        nse_delta=("change_nse", "median"),
        nse_better=("change_nse", lambda x: (x > 0).sum()),
        bias_delta=("change_abs_bias", "median"),
        bias_better=("change_abs_bias", lambda x: (x < 0).sum()),
    )
    result.to_csv(HERE / "lumped_summary.csv", float_format="%.9g")
    print(result.round(4).to_string())


if __name__ == "__main__":
    main()
