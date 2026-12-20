from pathlib import Path

import pandas as pd

from .basedataset import check_index
from .camelsus import CamelsUS


class HourlyCamelsDataset(CamelsUS):
    def _load_basin_data(self, basin):
        root = Path(self.cfg.data_dir) / "hourly"
        f = self.indexed_file(root / self.cfg.forcings, "*.csv", basin, "_")
        x = check_index(pd.read_csv(f, index_col=0, parse_dates=True), f)
        q = self.indexed_file(root, "**/*usgs-hourly.csv", basin, "-")
        return x.join(load_hourly_us_discharge(self.cfg.data_dir, basin, q), how="left")


def load_hourly_us_discharge(data_dir, basin, file_path=None):
    if file_path is None:
        files = list((Path(data_dir) / "hourly").glob(f"**/{basin}-usgs-hourly.csv"))
        if len(files) != 1:
            raise ValueError(f"Expected one discharge file for {basin}, got {files}")
        file_path = files[0]
    df = pd.read_csv(file_path, index_col="date", parse_dates=["date"])[["QObs(mm/h)"]]
    return check_index(df, file_path).where(df >= 0)
