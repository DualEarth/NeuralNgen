"""Measure local skill and anomaly recovery against both synthetic worlds."""

import argparse

import numpy as np
import pandas as pd
import torch
from anomaly import check, evaluate
from panels import HERE
from teacher import Scenario


def cases(scenario):
    studies, _ = scenario.cases()
    for s in studies:
        g = s.camels_source["gauge_id"]
        net = s.domain.network
        a = np.array(net.area_km2)
        w = a / a.sum()
        with np.load(scenario.cache / f"{g}_teacher.npz") as d:
            np.testing.assert_array_equal(d["divide"], net.divide_ids)
            y = d["q"]
        yield (g, s, w, y, (("fit", s.train), ("future", s.validation)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--passes", type=int, default=100)
    p.add_argument("--uniform-only", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(1)
    check()
    results = []
    local = []
    for driver in [Scenario(False), Scenario(True)]:
        data = list(cases(driver))
        labels = "spatial" if driver.spatial else "shared"
        for train in (None, Scenario(False), Scenario(True)):
            if opts.uniform_only and train and train.spatial:
                continue
            fit = (
                "spatial"
                if train and train.spatial
                else "shared"
                if train
                else "exact_mean"
            )
            rows, detail = [], []
            if train is None:
                evaluate(data, "area_mean_oracle", rows, detail)
            else:
                for kind in ("identity", "layers"):
                    file = train.cache / f"{kind}_{opts.seed}_{opts.passes}.pt"
                    evaluate(data, kind, rows, detail, file)
            results.extend([{**d, "trained": fit, "weather": labels} for d in rows])
            local.extend([{**d, "trained": fit, "weather": labels} for d in detail])
    df = pd.DataFrame(results)
    splits = ["weather", "trained", "method", "period"]
    out = df.groupby(splits).agg(
        gauges=("gauge", "size"),
        med_area_nse=("mean_depth_nse", "median"),
        anomaly_skill=("anomaly_skill", "median"),
        better_than_flat=("anomaly_skill", lambda z: (z > 1e-10).sum()),
        passes=("passed", "sum"),
        flat_passes=("flat_passed", "sum"),
    )
    detail = pd.DataFrame(local)
    out["median_local_nse"] = detail.groupby(splits).nse.median()
    out["median_local_abs_bias"] = detail.groupby(splits).bias_pct.apply(
        lambda x: x.abs().median()
    )
    print(out.round(4).to_string())
    if not opts.uniform_only:
        df.to_csv(HERE / "spatial_contrast.csv", index=False, float_format="%.10g")
        detail.to_csv(HERE / "spatial_divides.csv", index=False, float_format="%.10g")
        out.to_csv(HERE / "spatial_summary.csv", float_format="%.10g")


if __name__ == "__main__":
    main()
