"""Identify the storm driving a spatial error in one synthetic catchment."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from anomaly import paired
from independent import predict, restore
from panels import HERE
from teacher import Scenario, rainfall_runoff

GAUGE = "08082700"


def get_site(spatial):
    source, _ = Scenario(spatial).cases()
    return next(s for s in source if s.camels_source["gauge_id"] == GAUGE)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    s = get_site(True)
    d = s.domain
    fit, later = s.train, s.validation
    begin = d.times.get_loc("2010-04-16 02:00:00")
    event = slice(begin, d.times.get_loc("2010-04-18 06:00:00"))
    week = slice(begin, begin + 168)
    assert later.start < begin and week.stop < later.stop
    weather = d.forcing[:, : later.stop].numpy()
    plain = get_site(False).domain.forcing[0, : later.stop, 0].numpy()
    area = np.asarray(d.network.area_km2)
    w = area / area.sum()
    assert (
        plain[begin - 24 : begin].max()
        == plain[event.stop : event.stop + 24].max()
        == 0
    )
    np.testing.assert_allclose(plain[event].sum(), 108.7, atol=1e-5)
    # The boundaries of this one storm are fixed across all four fields.
    fields = {}
    for key in ("original", "event", "others", "uniform_event"):
        x = weather.copy()
        if key == "others":
            use = np.ones(len(plain), dtype=bool)
            use[: later.start] = False
            use[event] = False
            x[:, use, 0] = 2 * plain[use] - x[:, use, 0]
        if key == "event":
            x[:, event, 0] = 2 * plain[event] - x[:, event, 0]
        if key == "uniform_event":
            x[:, event, 0] = plain[event]
        np.testing.assert_allclose(w @ x[:, :, 0], plain, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(x[:, : later.start], weather[:, : later.start])
        assert x[:, :, 0].min() >= 0
        fields[key] = x

    forcing = torch.from_numpy(np.concatenate(list(fields.values())))
    attr = d.attributes.repeat(len(fields), 1)
    truth, _, _ = rainfall_runoff(forcing.numpy(), attr.numpy())
    target = np.split(truth, len(fields))
    results = []
    for step in (1, 100):
        learner = restore(Scenario(True).cache / f"layers_101_{step}.pt")
        # Match the original 23-divide batch size and row order. Pooled CPU
        # blocks can round identical histories differently by row position.
        estim = []
        for field in fields.values():
            padded = d.forcing.clone()
            padded[:, : later.stop] = torch.from_numpy(field)
            replay = replace(s, domain=replace(d, forcing=padded))
            estim.append(predict(replay, learner).astype(float))
        for (label, x), y, pred in zip(fields.items(), target, estim, strict=True):
            nse, bias = paired(y[:, later], pred[:, later])
            np.testing.assert_array_equal(
                pred[:, : later.start], estim[0][:, : later.start]
            )
            np.testing.assert_allclose(
                y[:, : later.start], target[0][:, : later.start], rtol=0, atol=1e-12
            )
            for i, div in enumerate(d.network.divide_ids):
                rainy = x[i, event, 0].sum()
                previous = np.convolve(
                    x[i, fit, 0], np.ones(event.stop - begin), "valid"
                ).max()
                err = (pred[i] - y[i]) ** 2
                results.append(
                    {
                        "gauge": GAUGE,
                        "divide": div,
                        "case": label,
                        "pass_count": step,
                        "elevation_m": float(attr[i, 0]),
                        "weight": w[i],
                        "storm_rain_mm": rainy,
                        "largest_training_52h_mm": previous,
                        "true_week_mm": y[i, week].sum(),
                        "pred_week_mm": pred[i, week].sum(),
                        "true_peak_mm_h": y[i, week].max(),
                        "pred_peak_mm_h": pred[i, week].max(),
                        "peak_lag_h": int(pred[i, week].argmax() - y[i, week].argmax()),
                        "week_sse_pct": 100 * err[week].sum() / err[later].sum(),
                        "nse": nse[i],
                        "bias_pct": bias[i],
                    }
                )
    df = pd.DataFrame(results)
    check = pd.read_csv(HERE / "storm_swap_divides.csv", dtype={"gauge": str})
    ref = check[
        (check.gauge == GAUGE)
        & (check.method == "layers")
        & ~check.flip_before
        & ~check.flip_future
    ]
    ref = ref.rename(columns={"step": "pass_count"})
    key = ["pass_count", "divide"]
    a, b = (f.set_index(key).sort_index() for f in (ref, df[df.case == "original"]))
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a.nse, b.nse, atol=1e-9, rtol=1e-9)
    df.to_csv(HERE / "april_event.csv", index=False, float_format="%.11g")
    rank = (
        df[df.case == "original"]
        .query("pass_count==100")
        .set_index("divide")
        .elevation_m.rank()
    )
    df["zone"] = pd.cut(
        df["divide"].map(rank), bins=[0, 12, 13, 23], labels=["low", "mixed", "high"]
    )
    print(
        df.groupby(["pass_count", "case", "zone"], observed=True)[
            [
                "nse",
                "storm_rain_mm",
                "largest_training_52h_mm",
                "true_peak_mm_h",
                "pred_peak_mm_h",
                "week_sse_pct",
            ]
        ]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
