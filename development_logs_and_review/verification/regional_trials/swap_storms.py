"""Do local skill losses follow storm placement or a specific tributary?

Use only synthetic data and previously fitted weights. Reverse the spatial
contrast for all weather before the evaluation, only after it, or throughout.
Each hour's catchment rainfall remains unchanged. Rebuild the storage-model
truth for the same input history used to drive the LSTM.
"""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import torch
from anomaly import metrics
from independent import predict, restore
from panels import HERE
from replay import log
from teacher import Scenario, rainfall_runoff


def evaluate(study, models, original, shared):
    gauge = study.camels_source["gauge_id"]
    d = study.domain
    w = np.asarray(d.network.area_km2)
    w = w / w.sum()
    end, split = study.validation.stop, study.validation.start
    baseline = d.forcing[:, :end, 0].numpy()
    mean = shared.domain.forcing[0, :end, 0].numpy()
    assert shared.domain.network.divide_ids == d.network.divide_ids
    assert shared.validation == study.validation
    np.testing.assert_allclose(w @ baseline, mean, atol=1e-12, rtol=1e-12)
    basin = []
    local = []
    for before, after in product([False, True], repeat=2):
        weather = d.forcing.clone()
        rain = weather[:, :end, 0].numpy()
        for cut, reverse in [(slice(0, split), before), (slice(split, end), after)]:
            if reverse:
                rain[:, cut] = 2 * mean[cut] - baseline[:, cut]
        assert rain.min() >= 0
        np.testing.assert_allclose(w @ rain, mean, atol=1e-12, rtol=1e-12)
        source = replace(study, domain=replace(d, forcing=weather))
        truth, _, balance = rainfall_runoff(
            weather[:, :end].numpy(), d.attributes.numpy()
        )
        assert balance < 1e-8
        if not before and not after:
            np.testing.assert_allclose(truth, original, rtol=1e-12, atol=1e-12)
        future = study.validation
        y = truth[:, future]
        for (method, step), model in models.items():
            x = predict(source, model)[:, future].astype(float)
            info = {
                "gauge": gauge,
                "method": method,
                "step": step,
                "flip_before": before,
                "flip_future": after,
            }
            stats, nse, bias, _, _ = metrics(y, x, w)
            basin.append({**info, **stats})
            for i, div in enumerate(d.network.divide_ids):
                err = x[i] - y[i]
                sq = err**2
                worst = np.convolve(sq, np.ones(168), "valid")
                worst_start = int(np.argmax(worst))
                local.append(
                    {
                        **info,
                        "divide": div,
                        "weight": w[i],
                        "elevation_m": float(d.attributes[i, 0]),
                        "prior_rain_mm": rain[i, :split].sum(),
                        "future_rain_mm": rain[i, split:].sum(),
                        "true_depth_mm": y[i].sum(),
                        "pred_depth_mm": x[i].sum(),
                        "true_sd_mm_h": y[i].std(),
                        "pred_sd_mm_h": x[i].std(),
                        "rmse_mm_h": np.sqrt(sq.mean()),
                        "worst_7d_start": str(d.times[split + worst_start]),
                        "worst_7d_sse_pct": 100 * worst.max() / sq.sum(),
                        "nse": nse[i],
                        "bias_pct": bias[i],
                        "qualified": (nse[i] >= 0.5 and abs(bias[i]) <= 25),
                    }
                )
    log("placement", gauge, len(local))
    return basin, local


def main():
    torch.set_num_threads(1)
    scenario = Scenario(True)
    spatial, _ = scenario.cases()
    plain, _ = Scenario(False).cases()
    models = {
        (m, k): restore(scenario.cache / f"{m}_101_{k}.pt")
        for m in ("identity", "layers")
        for k in (1, 100)
    }
    basin, local = [], []
    for study, shared in zip(spatial, plain, strict=True):
        g = study.camels_source["gauge_id"]
        with np.load(scenario.cache / f"{g}_teacher.npz") as archive:
            np.testing.assert_array_equal(
                archive["divide"], study.domain.network.divide_ids
            )
            b, l = evaluate(study, models, archive["q"], shared)
            basin.extend(b)
            local.extend(l)
    df = pd.DataFrame(local)
    assert len(df) == 16 * 116
    gpu = pd.read_csv(HERE / "recovery_spatial.csv", dtype={"gauge": str})
    gpu = gpu.query(
        'period=="future" and level=="divide" and pass_count in (1,100)'
    ).rename(columns={"location": "divide", "pass_count": "step"})
    cpu = df[~df.flip_before & ~df.flip_future]
    key = ["gauge", "method", "step", "divide"]
    a, b = (frame.set_index(key).sort_index() for frame in (gpu, cpu))
    assert a.index.is_unique and a.index.equals(b.index)
    for col in ("nse", "bias_pct"):
        print(col, "maximum CPU versus GPU difference", (a[col] - b[col]).abs().max())
    assert (a.nse.ge(0.5) & a.bias_pct.abs().le(25)).eq(b.qualified).all()
    i = ["gauge", "method", "flip_before", "flip_future", "divide"]
    wide = df.pivot(index=i, columns="step", values="nse")
    df = df.merge(
        (wide[100] - wide[1]).rename("nse_gain"), on=i, how="left", validate="m:1"
    )
    assert df.nse_gain.notna().all()
    df.to_csv(HERE / "storm_swap_divides.csv", index=False, float_format="%.10g")
    pd.DataFrame(basin).to_csv(
        HERE / "storm_swap_gauges.csv", index=False, float_format="%.10g"
    )
    print(
        df.query('step==100 and gauge=="08082700"')
        .groupby(["method", "flip_before", "flip_future"])
        .agg(
            improved=("nse_gain", lambda z: (z > 0).sum()),
            nse=("nse", "median"),
            qualified=("qualified", "sum"),
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
