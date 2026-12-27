"""Repeat the middle pilot checkpoint through the full CUDA validation loop.

The original run saved hourly predictions for the two record-setting passes.
This independent replay checks paired metrics from the remaining pass, after
the per-gauge pre-routing columns were added. It never changes run artifacts.
"""

import numpy as np
import pandas as pd
import torch
from owp_regional import RegionalStudy, recipe
from panels import HERE, OUT
from verify_workflow import RUN, prepare

from neuralngen.distributed import training as tr
from neuralngen.distributed.owp import OWPLSTM


def main():
    torch.set_num_threads(1)
    source, _ = prepare()
    cfg = RUN / "epoch-002/config.yml"
    frozen = OWPLSTM.from_owp(cfg).requires_grad_(False)
    ck = torch.load(RUN / "latest.pt", weights_only=True, map_location="cpu")
    assert frozen.source_epoch == 2 and ck["history"][1]["pass_count"] == 10
    region = RegionalStudy(source, device="cuda", response_recipe=recipe())
    assert region.signature == ck["fingerprint"] == frozen.fit_signature
    region.prepare_routing(required=str(region.device))
    with tr._recurrent_precision(ck):
        result = region.validation(frozen)
    summary = result.summary(len(source))
    for key, actual in summary.items():
        np.testing.assert_allclose(
            actual, ck["history"][1][key], rtol=1e-12, atol=1e-12
        )
    serial = pd.read_csv(HERE / "workflow_timing.csv", dtype={"gauge": str})
    ids = {s.gauges[0].location_id: s.camels_source["gauge_id"] for s in source}
    direct_keys = [
        "direct_nse",
        "direct_volume_bias_pct",
        "direct_rmse_m3s",
        "direct_correlation_lag_h",
        "routed_correlation_lag_h",
    ]
    keys = direct_keys + ["nse", "volume_bias_pct"]
    rows = []
    for part, frame in [("fit", result.fitting), ("future", result.metrics)]:
        expected = serial[(serial.period == part) & (serial.epoch == 2)].set_index(
            "location_id"
        )
        a = frame.set_index("location_id")[keys].sort_index()
        b = expected[keys].sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-8, atol=1e-9)
        out = a.copy()
        out["gauge"] = out.index.map(ids)
        out["period"] = part
        out["max_abs_cms"] = np.nan
        if part == "future":
            for name, group in result.series.groupby("location_id"):
                path = (
                    OUT
                    / "workflow_timing/frozen"
                    / frozen.digest().hex()
                    / f"{ids[name]}_0.npz"
                )
                with np.load(path) as archive:
                    ref = archive["q"][-len(group) :]
                np.testing.assert_allclose(
                    group.predicted_m3s, ref, rtol=1e-8, atol=1e-8
                )
                out.loc[name, "max_abs_cms"] = np.abs(
                    group.predicted_m3s.to_numpy() - ref
                ).max()
        rows.append(out.reset_index())
    merged = pd.concat(rows, ignore_index=True)
    assert len(merged) == 16
    print("maximum discharge difference", merged.max_abs_cms.max())
    merged.to_csv(HERE / "repeated_replay.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
