# src/neuralngen/dataset/camelsus.py

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neuralngen.dataset.basedataset import BaseDataset


class CamelsUS(BaseDataset):
    """
    Base class for CAMELS US datasets, shared by daily and hourly readers.

    All specific implementations should override `_load_basin_data`.
    """

    def __init__(
        self,
        cfg,
        is_train=None,
        period="train",
        run_dir=None,
        do_load_scalers=True,
        keep_raw=False,
    ):
        super().__init__(cfg, period, run_dir, do_load_scalers, keep_raw)

    def indexed_file(self, folder, pattern, basin, separator):
        key = (folder, pattern)
        if key not in self.files:
            index = {}
            for path in folder.glob(pattern):
                index.setdefault(path.name.split(separator)[0], []).append(path)
            self.files[key] = index
        matches = self.files[key].get(basin, [])
        if not matches:
            raise FileNotFoundError(f"No {pattern} for {basin} in {folder}")
        if len(matches) != 1:
            raise ValueError(f"Multiple files for {basin}: {matches}")
        return matches[0]

    def _load_static_attributes(self) -> pd.DataFrame:
        return load_camels_us_attributes(
            self.cfg.data_dir,
            basins=self.basins,
            attributes_to_keep=self.cfg.static_attributes,
        )


def load_camels_us_attributes(
    data_dir: Path,
    basins: list[str] | None = None,
    attributes_to_keep: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load static attributes from CAMELS attribute files,
    keeping only selected attributes plus lat/lon.

    Parameters
    ----------
    data_dir : Path
        Root CAMELS data directory.
    basins : List[str]
        List of basin IDs to load.
    attributes_to_keep : List[str]
        Names of attributes to keep as static features.
        lat, lon are always kept separately.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by gauge_id, containing only
        attributes_to_keep plus lat/lon.
    """
    attributes_path = Path(data_dir) / "camels_attributes_v2.0"
    if not attributes_path.exists():
        raise RuntimeError(f"Attribute folder not found at {attributes_path}")

    txt_files = attributes_path.glob("camels_*.txt")

    dfs = []
    for txt_file in txt_files:
        df_temp = pd.read_csv(txt_file, sep=";", header=0, dtype={"gauge_id": str})
        df_temp = df_temp.set_index("gauge_id")
        if not df_temp.index.is_unique:
            raise ValueError(f"Duplicate gauge_id in {txt_file}")
        dfs.append(df_temp)

    if not dfs:
        raise FileNotFoundError(f"No attribute tables in {attributes_path}")
    df = pd.concat(dfs, axis=1)

    # Add derived HUC code if present
    if "huc_02" in df.columns:
        df["huc"] = df["huc_02"].apply(lambda x: str(x).zfill(2))
        df = df.drop("huc_02", axis=1)

    if basins:
        if any(b not in df.index for b in basins):
            raise ValueError("Some basins are missing static attributes.")
        df = df.loc[basins]

    # Always keep lat/lon separately
    required_cols = ["gauge_lat", "gauge_lon", "area_gages2"]
    cols_to_keep = required_cols.copy()

    # Only keep attributes listed in config
    if attributes_to_keep:
        for attr in attributes_to_keep:
            if attr in df.columns:
                cols_to_keep.append(attr)
            else:
                raise ValueError(f"Attribute {attr} not found in CAMELS attributes.")

    # Drop any columns not explicitly selected
    df = df.loc[:, list(dict.fromkeys(cols_to_keep))]

    return df
