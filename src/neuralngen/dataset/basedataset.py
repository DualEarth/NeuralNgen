"""Regular time grids with explicit forcing gaps and masked observations."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .batches import chunk_bounds
from .normalization import apply_scalers, compute_scalers, load_scalers, save_scalers


def basin_ids(path):
    ids = Path(path).read_text().splitlines()
    ids = [s.strip() for s in ids]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Expected unique nonempty basin IDs in {path}")
    return ids


def check_index(df, source):
    ix = df.index
    if (
        not isinstance(ix, pd.DatetimeIndex)
        or ix.hasnans
        or not ix.is_unique
        or not ix.is_monotonic_increasing
    ):
        raise ValueError(f"{source}: expected ordered unique timestamps")
    return df


class BaseDataset(Dataset):
    def __init__(self, cfg, period, run_dir=None, do_load_scalers=True, keep_raw=False):
        self.cfg, self.period = cfg, period
        self.basins = basin_ids(cfg[f"{period}_basin_file"])
        self.basin_info = {}
        self.files = {}
        attrs = self._load_static_attributes().loc[self.basins]
        static = attrs[cfg.static_attributes].astype(float)
        if not np.isfinite(static.to_numpy()).all():
            raise ValueError("Nonfinite static features")
        step = "h" if cfg.dataset == "hourly_camels_us" else "D"
        start = cfg[f"{period}_start_date"]
        stop = cfg[f"{period}_end_date"] + pd.Timedelta(days=1)
        self.dates = pd.date_range(start, stop, freq=step, inclusive="left")
        self.dynamic_inputs, self.targets, self.segments = {}, {}, {}
        if keep_raw:
            self.targets_raw = {}
        for b in self.basins:
            row = attrs.loc[b]
            self.basin_info[b] = {
                "gauge_id": b,
                "gauge_lat": float(row.gauge_lat),
                "gauge_lon": float(row.gauge_lon),
                "basin_area_km2": float(row.area_gages2),
            }
            df = check_index(self._load_basin_data(b), b)
            if df.index.tz is not None or not df.index.equals(df.index.floor(step)):
                raise ValueError(
                    f"{b}: timestamps must be on the configured naive time grid"
                )
            df = df.reindex(self.dates).replace([np.inf, -np.inf], np.nan)
            x = df[cfg.dynamic_inputs].astype(float)
            y = df[cfg.target_variables].astype(float)
            valid = x.notna().all(axis=1).to_numpy()
            y.loc[~valid, :] = np.nan
            edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            self.segments[b] = [(int(i), int(j)) for i, j in edges.reshape(-1, 2)]
            self.dynamic_inputs[b], self.targets[b] = x, y
            if keep_raw:
                self.targets_raw[b] = y

        def scale(name, frames, columns):
            if not do_load_scalers:
                return {}
            if run_dir is None:
                raise ValueError("Scaling requires run_dir")
            path = Path(run_dir) / "scalers" / f"{name}.json"
            if period == "train":
                path.parent.mkdir(parents=True, exist_ok=True)
                stats = compute_scalers(frames, columns)
                save_scalers(stats, path)
            else:
                stats = load_scalers(path)
                if list(stats) != list(columns):
                    raise ValueError(f"Feature order mismatch in {path}")
            return stats

        self.static_scalers = scale("static", [static], cfg.static_attributes)
        self.dyn_scalers = scale(
            "dynamic_inputs", self.dynamic_inputs.values(), cfg.dynamic_inputs
        )
        self.target_scalers = scale(
            "targets", self.targets.values(), cfg.target_variables
        )
        static = apply_scalers(static, self.static_scalers)
        # Own writable storage once per basin for torch.from_numpy window views.
        self.static_attributes = {}
        for b in self.basins:
            self.static_attributes[b] = static.loc[b].to_numpy(
                dtype=np.float32, copy=True
            )
            for frames, stats in [
                (self.dynamic_inputs, self.dyn_scalers),
                (self.targets, self.target_scalers),
            ]:
                frames[b] = apply_scalers(frames[b], stats).to_numpy(
                    dtype=np.float32, copy=True
                )
        self.window_size = cfg.sequence_length + cfg.batch_timesteps
        self.samples = []
        self._ends = []
        for basin in self.basins:
            for start, stop in self.segments[basin]:
                for i, end in chunk_bounds(
                    start,
                    stop,
                    cfg.sequence_length,
                    cfg.batch_timesteps,
                    cfg.batch_timesteps,
                ):
                    self.samples.append((basin, i - cfg.sequence_length))
                    self._ends.append(end)

    def __len__(self):
        return len(self.samples)

    @property
    def total_windows(self):
        return len(self)

    def __getitem__(self, idx):
        return self._load_window(*self.samples[idx], self._ends[idx])

    def _load_window(self, basin, start_idx, end_idx=None):
        if end_idx is None:
            stop = next(z for a, z in self.segments[basin] if a <= start_idx < z)
            end_idx = min(stop, start_idx + self.window_size)
        sl = slice(start_idx, end_idx)
        return {
            "x_d": torch.from_numpy(self.dynamic_inputs[basin][sl]),
            "x_s": torch.from_numpy(self.static_attributes[basin]),
            "y": torch.from_numpy(self.targets[basin][sl]),
            "x_info": dict(
                self.basin_info[basin], dates=self.dates[sl], start=start_idx
            ),
        }

    def _load_static_attributes(self):
        raise NotImplementedError

    def _load_basin_data(self, basin):
        raise NotImplementedError
