# src/neuralngen/utils/config.py

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from ruamel.yaml import YAML


class Config:
    """
    Lightweight config class for space-time LSTM training.

    Can read from:
    - YAML file
    - Python dictionary

    All keys ending in _dir, _file, or _path are converted to Path objects.
    All keys ending in _date are converted to pandas.Timestamp.
    Nested dictionaries are automatically converted to Config objects.
    """

    def __init__(self, yml_path_or_dict: str | Path | dict):
        if isinstance(yml_path_or_dict, (str, Path)):
            raw = self._read_yaml(Path(yml_path_or_dict))
        elif isinstance(yml_path_or_dict, dict):
            raw = yml_path_or_dict
        else:
            raise TypeError(f"Unsupported config input type: {type(yml_path_or_dict)}")

        self._cfg = self._wrap_nested(raw)
        self._parse_paths()
        self._parse_dates()

    def _read_yaml(self, path: Path) -> dict:
        yaml = YAML(typ="safe")
        with open(path, "r") as f:
            return yaml.load(f)

    def _wrap_nested(self, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: self._wrap_nested(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._wrap_nested(v) for v in data]
        else:
            return data

    def _parse_paths(self):
        for k, v in self._cfg.items():
            if any(k.endswith(x) for x in ["_dir", "_file", "_path"]):
                if isinstance(v, list):
                    self._cfg[k] = [
                        Path(x) if not isinstance(x, Path) else x for x in v
                    ]
                elif v is not None and not isinstance(v, Path):
                    self._cfg[k] = Path(v)

    def _parse_dates(self):
        for k, v in self._cfg.items():
            if k.endswith("_date"):
                if isinstance(v, list):
                    self._cfg[k] = [pd.to_datetime(x, format="%d/%m/%Y") for x in v]
                elif v is not None:
                    self._cfg[k] = pd.to_datetime(v, format="%d/%m/%Y")

    def as_dict(self) -> dict:
        return self._unwrap(self._cfg)

    def _unwrap(self, obj: Any) -> Any:
        """Convert nested Config objects back to dictionaries for serialization."""
        if isinstance(obj, Config):
            return obj.as_dict()
        elif isinstance(obj, dict):
            return {k: self._unwrap(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._unwrap(x) for x in obj]
        else:
            return obj

    def dump(self, out_path: Path):
        yaml = YAML()
        yaml.default_flow_style = False

        def serialize(v):
            if isinstance(v, dict):
                return {k: serialize(x) for k, x in v.items()}
            if isinstance(v, list):
                return [serialize(x) for x in v]
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, pd.Timestamp):
                return v.strftime("%d/%m/%Y")
            return v

        with open(out_path, "w") as f:
            yaml.dump(serialize(self.as_dict()), f)

    def validate(self, training=True, period="validation"):
        from neuralngen.dataset import dataset_class
        from neuralngen.dataset.basedataset import basin_ids

        required = {
            "dataset",
            "batch_sites",
            "batch_timesteps",
            "sequence_length",
            "hidden_size",
            "dynamic_inputs",
            "static_attributes",
            "target_variables",
            "data_dir",
            "forcings",
        }
        if training:
            required.update(
                [
                    "epochs",
                    "seed",
                    "epoch_coverage_factor",
                    "experiment_name",
                    "output_dir",
                    "device",
                    "learning_rate",
                    "variogram_weight",
                    "fdc_weight",
                    "residual_loss",
                    "residual_weight",
                ]
            )
        missing = required - self._cfg.keys()
        if missing:
            raise ValueError(f"Missing configuration keys {sorted(missing)}")
        dataset_class(self)
        for name in ("batch_sites", "batch_timesteps", "hidden_size") + (
            ("epochs", "epoch_coverage_factor") if training else ()
        ):
            if type(self[name]) != int or self[name] < 1:
                raise ValueError(f"Expected a positive integer for {name}")
        if type(self.sequence_length) != int or self.sequence_length < 0:
            raise ValueError("Invalid sequence_length")
        for key in ("batch_mode", "validation_batch_mode"):
            if getattr(self, key, "spatial") not in ("spatial", "temporal"):
                raise ValueError(f"Invalid {key}")
        if type(getattr(self, "persistent_state", False)) != bool:
            raise ValueError("persistent_state must be boolean")
        for key in ("dynamic_inputs", "target_variables", "static_attributes"):
            items = self[key]
            if (
                not isinstance(items, list)
                or (not items and key != "static_attributes")
                or len(set(items)) != len(items)
            ):
                raise ValueError(f"Invalid {key}")
        if set(self.target_variables).intersection(self.dynamic_inputs):
            raise ValueError("Target cannot be a simultaneous input")
        if training:
            stride = getattr(self, "train_stride", self.batch_timesteps)
            if (
                type(stride) != int
                or not 0 < stride <= self.batch_timesteps
                or (
                    getattr(self, "persistent_state", False)
                    and stride != self.batch_timesteps
                )
            ):
                raise ValueError("Invalid train_stride")
            for v in [self.learning_rate, getattr(self, "clip_gradient_norm", 1)]:
                if not math.isfinite(v) or v <= 0:
                    raise ValueError(
                        "Expected positive learning rate and clipping norm"
                    )
            device = torch.device(self.device or "cpu")
            if device.type == "cuda" and (
                not torch.cuda.is_available()
                or (device.index or 0) >= torch.cuda.device_count()
            ):
                raise ValueError("Requested CUDA device unavailable")
            if device.type == "mps" and not torch.backends.mps.is_available():
                raise ValueError("Requested MPS device unavailable")
            if self.variogram_weight and (
                getattr(self, "batch_mode", "spatial") != "spatial"
                or self.batch_sites < 2
            ):
                raise ValueError(
                    "Variogram requires spatial batches with multiple sites"
                )
        splits = {}
        for part in ("train", "validation", "test"):
            if part == "test" and part != period and "test_basin_file" not in self._cfg:
                continue
            if (
                not training
                and part != period
                and f"{part}_basin_file" not in self._cfg
            ):
                continue
            if any(
                f"{part}_{key}" not in self._cfg
                for key in ("start_date", "end_date", "basin_file")
            ):
                raise ValueError(f"Incomplete {part} split")
            a, b = self[f"{part}_start_date"], self[f"{part}_end_date"]
            if pd.isna(a) or pd.isna(b) or b < a:
                raise ValueError(f"Invalid {part} dates")
            length = ((b - a).days + 1) * (
                24 if self.dataset == "hourly_camels_us" else 1
            )
            if length <= self.sequence_length:
                raise ValueError(f"{part} is too short for warm-up")
            ids = set(basin_ids(self[f"{part}_basin_file"]))
            if training and part == "train" and self.variogram_weight and len(ids) < 2:
                raise ValueError("Spatial loss needs at least two training basins")
            splits[part] = (a, b, ids)
        for left, right in combinations(splits, 2):
            a, b, x = splits[left]
            c, d, y = splits[right]
            if max(a, c) <= min(b, d) and x & y:
                raise ValueError(f"Overlapping basin dates in {left} and {right}")

    def __getitem__(self, key: str) -> Any:
        value = self._cfg[key]
        if isinstance(value, dict):
            return Config(value)
        else:
            return value

    def __getattr__(self, item: str) -> Any:
        try:
            value = self._cfg[item]
            if isinstance(value, dict):
                return Config(value)
            else:
                return value
        except KeyError:
            raise AttributeError(f"No such config key: {item}")

    def __repr__(self):
        return f"Config({self._cfg})"
