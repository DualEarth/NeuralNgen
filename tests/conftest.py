import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen import Config


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def data(tmp_path):
    def make(hourly=False, gap=False, **overrides):
        ids = ["01000001", "01000002", "01000003"]

        def file(rel):
            path = tmp_path / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            return path

        basins = file("ids.txt")
        basins.write_text("\n".join(ids))
        file("camels_attributes_v2.0/camels_topo.txt").write_text(
            "gauge_id;gauge_lat;gauge_lon;area_gages2\n"
            + "".join(f"{b};{i + 40};-90;200\n" for i, b in enumerate(ids))
        )
        for i, b in enumerate(ids):
            if hourly:
                dates = pd.date_range("2001-01-01", periods=72, freq="h")
                x = pd.DataFrame({"rain": np.arange(72) + i}, index=dates)
                y = pd.DataFrame(
                    {"QObs(mm/h)": np.arange(72, dtype=float)}, index=dates
                )
                if gap and i == 0:
                    x = x.drop(dates[35])
                    y.iloc[29, 0] = -0.1
                x.to_csv(file(f"hourly/weather/{b}_x.csv"))
                y.to_csv(
                    file(f"hourly/usgs_streamflow/{b}-usgs-hourly.csv"),
                    index_label="date",
                )
            else:
                dates = pd.date_range("2001-01-01", periods=30)
                x = "lat\nlon\n86400000\nYear Mnth Day rain\n"
                y = ""
                for d in dates:
                    if not (gap and i == 0 and d.day == 16):
                        x += f"2001 1 {d.day} {i + d.day}\n"
                    value = -1 if gap and i == 0 and d.day == 14 else d.day
                    y += f"{b} 2001 1 {d.day} {value} A\n"
                file(f"basin_mean_forcing/weather/{b}_x_forcing_leap.txt").write_text(x)
                file(f"usgs_streamflow/{b}_streamflow_qc.txt").write_text(y)
        c = {
            "data_dir": tmp_path,
            "output_dir": tmp_path,
            "experiment_name": "qc",
            "seed": 12,
            "device": "cpu",
            "epochs": 1,
            "hidden_size": 4,
            "learning_rate": 0.001,
            "batch_sites": 2,
            "batch_timesteps": 3,
            "sequence_length": 2,
            "epoch_coverage_factor": 1,
            "dataset": "hourly_camels_us" if hourly else "daily_camels_us",
            "forcings": "weather",
            "static_attributes": ["gauge_lat"],
            "dynamic_inputs": ["rain"],
            "target_variables": ["QObs(mm/h)" if hourly else "QObs(mm/d)"],
            "residual_weight": 1,
            "residual_loss": "mse",
            "fdc_weight": 0,
            "variogram_weight": 0,
            "clip_gradient_norm": 1,
        }
        for i, period in enumerate(["train", "validation", "test"]):
            c[period + "_basin_file"] = basins
            c[period + "_start_date"] = f"{1 + i * (1 if hourly else 10)}/01/2001"
            c[period + "_end_date"] = f"{i + 1 if hourly else (i + 1) * 10}/01/2001"
        return Config({**c, **overrides})

    return make
