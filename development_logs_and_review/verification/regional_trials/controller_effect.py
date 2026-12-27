"""Separate the effect of the step controller during training and inference.

The 14-pass repetition holds the station order and all inputs fixed. For each
of the two sets of learned weights run both integration controllers, without
refitting. Retain all spin-up and unlabeled hours in the hydraulic trajectories.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import PLAN_DATA, ROOT, solve
from independent import predict, restore
from panels import HERE, OUT, PANELS, panel_case
from replay import log
from serial_channel import kernel
from stability import pair
from verify_workflow import RUN

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR

SCREEN = "pilot_decade_carried_101_14"


def inspect(g):
    fitted = g in PANELS["pilot"][0]
    s, _ = panel_case(PLAN_DATA["train"][g], g, "decade" if fitted else "short")
    net = s.domain.network
    area = np.asarray(net.area_km2)
    area = area / area.sum()
    frozen = OWPLSTM.from_owp(RUN / "epoch-003/config.yml").requires_grad_(False)
    export = predict(s, frozen)
    folder = OUT / SCREEN
    with np.load(folder / f"external14/{g}.npz") as f:
        assert f["digest"] == restore(folder / "pass14.pt").digest().hex()
        np.testing.assert_array_equal(f["divides"], net.divide_ids)
        assert (
            f["split"] == s.validation.start
            and f["start"] == s.domain.times[0].isoformat()
        )
        original = f["local"]
        assert original.shape == export.shape and export.shape[1] == s.validation.stop
    cache = OUT / "workflow_timing"
    records = []
    flows = {}
    for arm, depth, updated in [
        ("screen", original, ROOT / f"{SCREEN}_14"),
        ("workflow", export, cache / "frozen" / frozen.digest().hex()),
    ]:
        baseline, _ = solve(net, depth, 1.0, 0, cache / "baseline" / arm, g)
        current, _ = solve(net, depth, TRAINING_CFL_FACTOR, 0, updated, g)
        flows[arm] = baseline, current
    if not fitted:
        check = pd.read_csv(RUN / f"probe_{g}.csv")
        assert s.domain.times[s.validation].equals(pd.DatetimeIndex(check.time))
        np.testing.assert_allclose(
            flows["workflow"][1][s.validation],
            check.predicted_m3s,
            rtol=1e-8,
            atol=1e-8,
        )
    for label, cut in (
        {"fit": s.train, "future": s.validation} if fitted else {"probe": s.validation}
    ).items():
        y = s.observed[0, cut].numpy()
        rec = {"gauge": g, "period": label, "hours": len(y)}
        for arm, (base, new) in flows.items():
            rec[arm + "_flow_change_pct"] = (
                100 * abs(new[cut] - base[cut]).sum() / base[cut].sum()
            )
            for key, series in [("base", base), ("new", new)]:
                stats = score(y, series[cut])
                for col in ("nse", "bias_pct", "passed"):
                    rec[f"{arm}_{key}_{col}"] = stats[col]
        rec.update(
            pair(
                area,
                original[:, cut].astype(float),
                export[:, cut].astype(float),
                flows["screen"][1][cut],
                flows["workflow"][1][cut],
            )
        )
        records.append(rec)
    log("controller", g, len(records))
    return records


def main():
    torch.set_num_threads(1)
    kernel()
    known, probes = PANELS["pilot"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        df = pd.DataFrame(chain.from_iterable(pool.map(inspect, known + probes)))
    keys = ["gauge", "period"]
    df = df.set_index(keys).sort_index()
    assert len(df) == 20 and df.index.is_unique
    screen = pd.read_csv(HERE / "budget_pilot_gauges.csv", dtype={"gauge": str})
    production = pd.read_csv(HERE / "workflow.csv", dtype={"gauge": str})
    for arm, ref in [
        ("screen", screen[(screen["mode"] == "sv") & (screen.name == SCREEN)]),
        (
            "workflow",
            production[production.selected].rename(
                columns={"volume_bias_pct": "bias_pct"}
            ),
        ),
    ]:
        ref = ref.set_index(keys).sort_index()
        pd.testing.assert_index_equal(ref.index, df.index)
        for col in ("passed", "nse", "bias_pct"):
            np.testing.assert_allclose(
                df[f"{arm}_new_{col}"], ref[col], rtol=1e-8, atol=1e-8
            )
        print(
            arm,
            "changed decisions",
            (df[f"{arm}_new_passed"] != df[f"{arm}_base_passed"]).sum(),
        )
        print(arm, "max difference", df[f"{arm}_flow_change_pct"].max())
    df.to_csv(HERE / "controller_effect.csv", float_format="%.12g")
    print(df.groupby("period").median().T.round(6).to_string())


if __name__ == "__main__":
    main()
