"""Compare per-divide scaling with equal-basin, area-weighted input moments."""

import json

import numpy as np
import pandas as pd
import torch
from panels import HERE, PANELS, panel_case
from replay import PLAN

from neuralngen.distributed.data import new_regional_model
from neuralngen.distributed.owp import DYNAMIC_INPUTS, STATIC_ATTRIBUTES


def moments(studies):
    centers, variances = [], []
    for s in studies:
        x = s.domain.forcing[:, s.train]
        area = torch.tensor(s.domain.network.area_km2, dtype=torch.double)
        w = area / area.sum()
        a = s.domain.attributes
        if x.stride(0) == 0:
            var, mu = torch.var_mean(x[0], dim=0, unbiased=False)
        else:
            v, m = torch.var_mean(x, dim=1, unbiased=False)
            mu = w @ m
            var = w @ (v + (m - mu).square())
        z = w @ a
        centers.append(torch.cat([mu, z]))
        variances.append(torch.cat([var, w @ (a - z).square()]))
    c = torch.stack(centers)
    mean = c.mean(0)
    std = (torch.stack(variances) + (c - mean).square()).mean(0).sqrt()
    return mean, std


def setup(gauges):
    plan = json.loads(PLAN.read_text())
    assert set(gauges) <= plan["train"].keys()
    return [panel_case(plan["train"][g], g, "decade")[0] for g in gauges]


def main():
    plan = json.loads(PLAN.read_text())
    result = []
    for name, gauges in [
        ("pilot", PANELS["pilot"][0]),
        ("confirm", PANELS["confirm"][0]),
        ("regional", tuple(plan["train"])),
    ]:
        s = setup(gauges)
        counts = np.array([len(k.domain.network) for k in s])
        model = new_regional_model(tuple(s))
        mean, std = moments(s)
        before = model.input_mean.numpy()
        old_std = model.input_std.numpy()
        after = mean.numpy()
        for i, k in enumerate((*DYNAMIC_INPUTS, *STATIC_ATTRIBUTES)):
            result.append(
                {
                    "panel": name,
                    "gauges": len(s),
                    "divides": counts.sum(),
                    "feature": k,
                    "max_basin_share": counts.max() / counts.sum(),
                    "min_basin_share": counts.min() / counts.sum(),
                    "mean": before[i],
                    "std": old_std[i],
                    "area_mean": after[i],
                    "area_sd": float(std[i]),
                    "change_sd": (after[i] - before[i]) / old_std[i],
                    "scale_ratio": float(std[i]) / old_std[i],
                    "effective_count": counts.sum() ** 2 / (counts**2).sum(),
                }
            )
    d = pd.DataFrame(result)
    print(d.round(3).to_string(index=False))
    d.to_csv(HERE / "moments.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
