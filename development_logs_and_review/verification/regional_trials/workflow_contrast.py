"""Reconstruct the three pilot decisions with a serial channel and matched timing."""

from concurrent.futures import ProcessPoolExecutor
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import score
from hydraulic_score import PLAN_DATA, solve
from independent import predict
from panels import HERE, OUT, PANELS, panel_case
from replay import log
from serial_channel import kernel
from verify_workflow import RUN

from neuralngen.distributed.diagnostics import routing_contrast
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def compare(job):
    epoch, gauge = job
    cfg = RUN / f"epoch-{epoch:03d}"
    model = OWPLSTM.from_owp(cfg / "config.yml").requires_grad_(False)
    assert model.source_epoch == epoch
    s, _ = panel_case(PLAN_DATA["train"][gauge], gauge, "decade")
    net = s.domain.network
    (station,) = s.gauges
    depth = predict(s, model)
    local = (
        pd.read_csv(RUN / f"runoff_audit-{epoch:03d}.csv", float_precision="round_trip")
        .set_index("divide_id")
        .loc[list(net.divide_ids)]
    )
    for cut, metric in [
        (s.train, "train_runoff_mm"),
        (s.validation, "local_runoff_mm"),
    ]:
        np.testing.assert_allclose(
            depth[:, cut].astype(float).sum(1), local[metric], rtol=1e-12, atol=1e-11
        )
    q, stats = solve(
        net,
        depth,
        TRAINING_CFL_FACTOR,
        0,
        OUT / "workflow_timing" / "frozen" / model.digest().hex(),
        gauge,
    )
    direct = upstream_weights([s]) @ torch.from_numpy(depth).double()
    archived = cfg / "validation_predictions.csv"
    # Only record-setting candidates have archived hourly predictions.
    # All three have their paired NSE and bias histories checked below.
    max_difference = np.nan
    if archived.is_file():
        ref = pd.read_csv(
            cfg / "validation_predictions.csv", float_precision="round_trip"
        )
        obs = ref[ref.location_id == station.location_id]
        assert s.domain.times[s.validation].equals(pd.DatetimeIndex(obs.time))
        np.testing.assert_allclose(
            q[s.validation], obs.predicted_m3s, rtol=1e-8, atol=1e-8
        )
        np.testing.assert_allclose(
            s.observed[0, s.validation], obs.observed_m3s, rtol=1e-12
        )
        max_difference = float(
            np.max(np.abs(q[s.validation] - obs.predicted_m3s.to_numpy()))
        )
    rows = []
    for part, cut in [("fit", s.train), ("future", s.validation)]:
        raw = (
            routing_contrast(s, cut, direct[:, cut], torch.from_numpy(q[None, cut]))
            .iloc[0]
            .to_dict()
        )
        x = score(
            s.observed[0, cut].numpy(), direct[0, cut].numpy() * station.area_km2 / 3.6
        )
        routed = score(s.observed[0, cut].numpy(), q[cut])
        np.testing.assert_allclose(
            [
                raw["direct_nse"],
                raw["direct_volume_bias_pct"],
                raw["direct_correlation_lag_h"],
                raw["routed_correlation_lag_h"],
            ],
            [x["nse"], x["bias_pct"], x["lag_h"], routed["lag_h"]],
            atol=1e-10,
            rtol=1e-10,
        )
        rows.append(
            {
                "epoch": epoch,
                "gauge": gauge,
                "period": part,
                "direct_passed": x["passed"],
                "serial_nse": routed["nse"],
                "serial_bias_pct": routed["bias_pct"],
                **raw,
                "balance_m3": stats["max_balance_m3"],
                "max_validation_m3_s_difference": max_difference,
            }
        )
    log(epoch, gauge, "paired")
    return rows


def main():
    torch.set_num_threads(1)
    kernel()
    jobs = [(epoch, g) for epoch in (1, 2, 3) for g in PANELS["pilot"][0]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        direct = pd.DataFrame(chain.from_iterable(pool.map(compare, jobs)))
    scores = pd.read_csv(HERE / "workflow.csv", dtype={"gauge": str})
    keys = ["gauge", "epoch", "period", "location_id"]
    recorded = keys + ["nse", "volume_bias_pct", "passed", "pass_count"]
    data = direct.merge(
        scores.loc[scores.period != "probe", recorded], on=keys, validate="one_to_one"
    )
    assert len(data) == 48
    np.testing.assert_allclose(data.serial_nse, data.nse, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(
        data.serial_bias_pct, data.volume_bias_pct, rtol=1e-8, atol=1e-8
    )
    data.to_csv(HERE / "workflow_timing.csv", index=False, float_format="%.11g")
    fields = [
        "direct_nse",
        "nse",
        "direct_correlation_lag_h",
        "routed_correlation_lag_h",
    ]
    print(data.groupby(["period", "pass_count"])[fields].median().round(4).to_string())


if __name__ == "__main__":
    main()
