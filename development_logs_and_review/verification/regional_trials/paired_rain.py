"""Whole-record rainfall substitution during fitting, original weather at scoring.

The two alternatives have identical timestamps. For each pair of passes each
basin sees the original rainfall once and NLDAS once, in a seeded order.
Temperature, scaling, initial weights and scoring use the original archive.
"""

from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from owp_archive import _alternate
from panels import HERE

FILE = Path("/data/CAMELS_US/hourly/usgs-streamflow-nldas_hourly.nc")


class PairedRain:
    def __init__(self, data, seed, number):
        if number % 2:
            raise ValueError("Need matched pairs of complete passes")
        self.data = data
        self.limit = data.train.stop
        index = data.date[: self.limit]
        assert index[-1] < pd.Timestamp("2011-10-01")
        p = data.weather[:, : self.limit, 0]
        fields = []
        rows = []
        for i, gauge in enumerate(data.gauges):
            frame = _alternate(FILE, gauge, index)
            x = frame.total_precipitation.to_numpy(dtype=np.float64)
            assert (x >= 0).all() and np.isfinite(x).all()
            fields.append(x)
            ref, alt = p[i, data.train].cpu().numpy(), x[data.train]
            rows.append(
                {
                    "gauge": gauge,
                    "train_hours": len(ref),
                    "original_sum_mm": ref.sum(),
                    "alternate_sum_mm": alt.sum(),
                    "hourly_r": np.corrcoef(alt, ref)[0, 1],
                    "median_ratio": np.nanmedian(
                        pd.Series(alt, index=index[data.train]).resample("MS").sum()
                        / pd.Series(ref, index=index[data.train])
                        .resample("MS")
                        .sum()
                        .replace(0.0, np.nan)
                    ),
                }
            )
        self.summary = pd.DataFrame(rows)
        self.alternate = p.new_tensor(np.stack(fields))
        rng = torch.Generator().manual_seed(seed + 311)
        # Alternate assignment at each pair, without changing dropout noise.
        first = torch.rand((number // 2, len(p)), generator=rng) < 0.5
        self.mask = torch.stack((first, ~first), dim=1).reshape(number, -1).to(p.device)
        assert (self.mask.sum(0) == number // 2).all()

    def training(self, number):
        a = copy(self.data)
        a.weather = self.data.weather[:, : self.limit].clone()
        a.weather[:, :, 0] = torch.where(
            self.mask[number - 1, :, None], self.alternate, a.weather[:, :, 0]
        )
        return a


def verify():
    from panels import Arrays, panel

    torch.set_num_threads(1)
    rows = []
    for name in ("pilot", "confirm"):
        a = Arrays(*panel(name, "decade")[0], "cpu")
        x = PairedRain(a, 101, 14)
        rows.extend(x.summary.assign(panel=name).to_dict("records"))
        original = a.weather.clone()
        p = original[:, : a.train.stop]
        for i in range(1, 15, 2):
            b, c = x.training(i), x.training(i + 1)
            assert torch.equal(b.weather[:, :, 1], p[:, :, 1])
            assert torch.equal(c.weather[:, :, 1], p[:, :, 1])
            assert torch.equal(
                b.weather[:, :, 0] + c.weather[:, :, 0], p[:, :, 0] + x.alternate
            )
        assert torch.equal(a.weather, original)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "paired_rain.csv", index=False, float_format="%.10g")
    print(table.groupby("panel").hourly_r.describe())


if __name__ == "__main__":
    verify()
