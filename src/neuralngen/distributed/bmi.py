"""Hourly OWP catchment inference for the NextGen Python BMI adapter."""

from __future__ import annotations

import json
import math
import os
import re
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import WeakKeyDictionary, WeakValueDictionary

import numpy as np
import pandas as pd
import torch
from bmipy import Bmi

from . import _bmi_state as restart
from .data import _continuous, _hours
from .owp import OWPLSTM

PRECIPITATION = "atmosphere_water__liquid_equivalent_precipitation_rate"
TEMPERATURE = "land_surface_air__temperature"
DEPTH = "land_surface_water__runoff_depth"
DISCHARGE = "land_surface_water__runoff_volume_flux"
_INPUTS = (PRECIPITATION, TEMPERATURE)
_OUTPUTS = (DISCHARGE, DEPTH)
_UNITS = {PRECIPITATION: "mm h-1", TEMPERATURE: "K", DEPTH: "m", DISCHARGE: "m3 s-1"}
_HOUR = 3600

# NextGen constructs a Python object per divide. Reuse the inference weights
# inside one interpreter and release them when the last catchment finalizes.
_MODELS = WeakValueDictionary()
_BUNDLES = WeakKeyDictionary()
_MODEL_LOCK = Lock()


def _bundle_stamp(model):
    # Check for replacement in a running host without re-reading a potentially
    # large weight file for every divide.
    stamps = []
    for path in (
        *model.source_files,
        model.source_files[0].with_name("selection.json"),
    ):
        try:
            s = path.stat()
        except FileNotFoundError:
            stamps.append(None)
        else:
            stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return stamps


def _shared_model(config: Path) -> OWPLSTM:
    with _MODEL_LOCK:
        model = _MODELS.get(config)
        if model is None:
            # Other components can override PyTorch defaults in the same
            # interpreter. Checkpoints use OWP float32 hidden and cell states.
            with torch.device("cpu"):
                model = OWPLSTM.from_owp(config).eval().requires_grad_(False)
            _MODELS[config] = model
            _BUNDLES[model] = _bundle_stamp(model)
        elif _bundle_stamp(model) != _BUNDLES[model]:
            raise ValueError(f"OWP model bundle changed while in use: {config}")
        return model


def _attributes(record):
    attributes = {}
    for key in ("area_sqkm", "elev_mean", "slope_mean"):
        value = record.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Expected finite {key}")
        attributes[key] = float(value)
    if attributes["area_sqkm"] <= 0 or attributes["slope_mean"] < 0:
        raise ValueError("Expected positive area_sqkm and nonnegative slope_mean")
    return attributes


def _validate_forcing(forcing):
    if (
        forcing.dtype.kind not in "iuf"
        or not np.isfinite(forcing).all()
        or (forcing[..., 0] < 0).any()
        or (forcing[..., 1] <= 0).any()
    ):
        raise ValueError(
            "Expected finite nonnegative precipitation (mm/h) and positive temperature (K)"
        )


class CatchmentBMI(Bmi):
    """One ungauged catchment, independent recurrent state and hourly clock.

    The host supplies precipitation and temperature at the start of each hour.
    Outputs are the local depth over that hour and the corresponding average
    volumetric flow. The channel network is external to the catchment BMI.
    """

    def __init__(self):
        self._model = None

    def initialize(self, config_file: str) -> None:
        path = Path(config_file)
        config = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("train_cfg_file"), str)
            or not config["train_cfg_file"].strip()
        ):
            raise ValueError("Expected a JSON object with one train_cfg_file path")
        attributes = _attributes(config)
        duration = config.get("hours")
        if duration is not None and (type(duration) is not int or duration <= 0):
            raise ValueError("hours must be a positive integer")
        start_epoch = None
        if "start_time" in config:
            try:
                start = datetime.strptime(config["start_time"], "%Y-%m-%d %H:%M:%S")
            except (ValueError, TypeError) as exc:
                raise ValueError("Invalid UTC start_time") from exc
            if start.minute or start.second:
                raise ValueError("Expected start_time on a UTC hour")
            start_epoch = int(start.replace(tzinfo=timezone.utc).timestamp())
        basin_id = config.get("basin_id", path.stem)
        if not (
            (isinstance(basin_id, str) and basin_id.strip()) or type(basin_id) is int
        ):
            raise ValueError("Expected a nonempty basin_id")
        model_path = (path.parent / config["train_cfg_file"]).resolve(strict=True)
        model = _shared_model(model_path)
        if (
            "model_sha256" in config
            and config["model_sha256"] != restart.model_digest(model).hex()
        ):
            raise ValueError("OWP model differs from the exported realization")
        self._model = model
        self._start_epoch = start_epoch
        self._area = attributes["area_sqkm"]
        self._static = torch.tensor(
            [[attributes["elev_mean"], attributes["slope_mean"]]],
            dtype=torch.float64,
            device="cpu",
        )
        self._state = None
        self._time = 0
        self._duration = duration * _HOUR if duration else None
        self._start_offset = 0
        self._checkpoint = None
        self._basin_id = basin_id
        self._forcing = np.full(2, np.nan)
        # The C++ adapter reads/writes length-one arrays through get_value_ptr.
        # Keep these buffers stable until finalize or reinitialization.
        self._values = {
            PRECIPITATION: self._forcing[:1],
            TEMPERATURE: self._forcing[1:],
            DEPTH: np.zeros(1),
            DISCHARGE: np.zeros(1),
        }

    def _require_initialized(self):
        if self._model is None:
            raise RuntimeError("CatchmentBMI must be initialized")

    @torch.inference_mode()
    def update(self) -> None:
        self._require_initialized()
        if self._time + _HOUR > self.get_end_time():
            raise ValueError("Requested update beyond end time")
        _validate_forcing(self._forcing)
        x = torch.from_numpy(self._forcing).reshape(1, 1, 2)
        # A co-hosted model may have enabled bfloat16 autocast. State and
        # predictions must keep the same precision as standalone inference.
        with torch.autocast("cpu", enabled=False):
            runoff, state = self._model(x, self._static, self._state)
        mm = runoff.item()
        flow = mm * self._area / 3.6
        if not math.isfinite(flow) or mm < 0:
            raise FloatingPointError("Invalid runoff from catchment model")
        self._values[DEPTH][0] = mm / 1000
        self._values[DISCHARGE][0] = flow
        self._state = state
        self._time += _HOUR

    def update_until(self, time: float) -> None:
        """Advance to an exact hour, holding the current forcings constant."""
        self._require_initialized()
        if not self._time <= time <= self.get_end_time() or time % _HOUR:
            raise ValueError(
                "Expected a whole hour from the current time through end time"
            )
        while self._time < time:
            self.update()

    def finalize(self) -> None:
        self._model = self._state = self._static = self._checkpoint = None
        self._values = {}
        self._forcing = None

    def get_component_name(self):
        return "NeuralNgen OWP LSTM"

    def get_input_var_names(self):
        return _INPUTS

    def get_output_var_names(self):
        return _OUTPUTS

    def get_input_item_count(self):
        return len(_INPUTS)

    def get_output_item_count(self):
        return len(_OUTPUTS)

    def get_current_time(self):
        self._require_initialized()
        return float(self._time)

    def get_start_time(self):
        return 0.0

    def get_end_time(self):
        self._require_initialized()
        if self._duration is None:
            return np.finfo(float).max
        return float(self._start_offset + self._duration)

    def get_time_step(self):
        return float(_HOUR)

    def get_time_units(self):
        return "s"

    def get_var_grid(self, name):
        self.get_var_units(name)
        return 0

    def get_var_location(self, name):
        self.get_var_units(name)
        return "node"

    def get_var_type(self, name):
        return self.get_value_ptr(name).dtype.name

    def get_var_units(self, name):
        return restart.UNITS[name] if name in restart.UNITS else _UNITS[name]

    def get_var_nbytes(self, name):
        return self.get_value_ptr(name).nbytes

    def get_var_itemsize(self, name):
        return self.get_value_ptr(name).itemsize

    def _restart(self):
        self._require_initialized()
        if self._checkpoint is None:
            self._checkpoint = restart.Checkpoint(
                self._model, self._basin_id, self._area, self._static, self._start_epoch
            )
        return self._checkpoint

    def get_value_ptr(self, name):
        self._require_initialized()
        if name in restart.UNITS:
            return self._restart().values[name]
        return self._values[name]

    def get_value(self, name, dest):
        values = self.get_value_ptr(name)
        if dest.shape != values.shape:
            raise ValueError(f"Expected destination shape {values.shape}")
        np.copyto(dest, values)
        return dest

    def set_value(self, name, src):
        if name == restart.CREATE:
            self._restart().capture(
                self._time,
                self._time - self._start_offset,
                self._forcing,
                self._values[DEPTH][0],
                self._values[DISCHARGE][0],
                self._state,
            )
            return
        if name == restart.FREE:
            self._restart().free()
            return
        if name == restart.SIZE:
            self._restart().prepare(np.asarray(src))
            return
        if name == restart.STATE:
            elapsed, forcing, depth, flow, state = self._restart().decode(
                np.asarray(src)
            )
            # ngen re-anchors forcing time to the restored clock. The new
            # realization supplies its own duration of subsequent updates.
            self._start_offset = self._time = elapsed
            self._forcing[:] = forcing
            self._values[DEPTH][0] = depth
            self._values[DISCHARGE][0] = flow
            self._state = state
            return
        if name not in _INPUTS:
            raise KeyError(f"Unknown input {name}")
        if np.ma.is_masked(src):
            raise ValueError("Masked forcing values are unsupported")
        values = np.asarray(src)
        if values.shape != (1,) or values.dtype.kind not in "iuf":
            raise ValueError("Expected one numeric input value")
        np.copyto(self.get_value_ptr(name), values)

    @staticmethod
    def _check_index(inds):
        indices = np.asarray(inds)
        if indices.shape != (1,) or indices.dtype.kind not in "iu" or indices[0] != 0:
            raise IndexError("The only valid scalar index is [0]")

    def get_value_at_indices(self, name, dest, inds):
        self._check_index(inds)
        return self.get_value(name, dest)

    def set_value_at_indices(self, name, inds, src):
        self._check_index(inds)
        self.set_value(name, src)

    @staticmethod
    def _check_grid(grid):
        if grid != 0:
            raise ValueError("The only valid scalar grid is 0")

    def get_grid_size(self, grid):
        self._check_grid(grid)
        return 1

    def get_grid_rank(self, grid):
        return self.get_grid_size(grid)

    def get_grid_type(self, grid):
        self._check_grid(grid)
        return "scalar"

    def get_grid_shape(self, grid, shape):
        shape[:] = self.get_grid_size(grid)
        return shape

    def get_grid_node_count(self, grid):
        return self.get_grid_size(grid)

    def get_grid_edge_count(self, grid):
        self._check_grid(grid)
        return 0

    def get_grid_face_count(self, grid):
        self._check_grid(grid)
        return 0

    # Scalar BMI variables have no spatial coordinates or mesh connectivity.
    def _no_geometry(self, grid, *args, **kwargs):
        self._check_grid(grid)
        raise NotImplementedError("No geometry for the scalar catchment grid")

    get_grid_origin = get_grid_spacing = _no_geometry
    get_grid_x = get_grid_y = get_grid_z = _no_geometry
    get_grid_edge_nodes = get_grid_face_edges = _no_geometry
    get_grid_face_nodes = get_grid_nodes_per_face = _no_geometry


def write_realization(directory, model_config, catchments, times, forcing) -> Path:
    """Write an hourly NextGen CSV realization for a collection of divides.

    Pass one mapping per divide in forcing order, each containing divide_id,
    area_sqkm, elev_mean (m), slope_mean (m/km). The array is [site,time,2]
    ordered by APCP_surface (mm/h), TMP_2maboveground (K). Each timestamp
    is the UTC start of the corresponding forcing interval. The realization
    references the exported OWP training config at its absolute path.
    """
    return _write_realization(directory, model_config, catchments, times, forcing, {})


@contextmanager
def _staged_realization(root, selectors):
    # A realization can share an existing work directory with input GeoJSONs.
    # Keep its manifest invisible until every referenced file is complete.
    names = (*selectors, "realization.json")
    folders = ("bmi", "forcing", "outputs")
    for name in names:
        path = root / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    for name in folders:
        folder = root / name
        if folder.is_symlink() or (
            folder.exists() and (not folder.is_dir() or any(folder.iterdir()))
        ):
            raise FileExistsError(folder)

    existing = root.exists()
    parent = root if existing else root.parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as work:
        stage = Path(work) / "deployment"
        stage.mkdir()
        for name in folders:
            (stage / name).mkdir()
        for name, ids in selectors.items():
            with (stage / name).open("x", encoding="utf-8") as stream:
                stream.write(",".join(ids) + "\n")
        yield stage
        if not existing:
            if root.exists() or root.is_symlink():
                raise FileExistsError(root)
            stage.rename(root)
        else:
            for name in folders:
                (stage / name).rename(root / name)
            for name in names:
                os.link(stage / name, root / name)


def _write_realization(directory, model_config, catchments, times, forcing, selectors):
    root = Path(directory).resolve()
    model_path = Path(model_config).resolve(strict=True)
    # Preserve raw strings for strict calendar/offset validation. Datetime
    # objects can include mixed time zones or repeat local hours at fall-back.
    if not isinstance(times, pd.DatetimeIndex):
        times = [
            pd.Timestamp(stamp).isoformat()
            if isinstance(stamp, (date, np.datetime64))
            else stamp
            for stamp in times
        ]
    times = _hours(times)
    _continuous(times)
    sites = {}
    for record in catchments:
        name = record["divide_id"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or name in sites
        ):
            raise ValueError(f"Invalid or duplicate divide_id {name!r}")
        sites[name] = _attributes(record)
    if np.ma.is_masked(forcing):
        raise ValueError("Masked forcing values are unsupported")
    forcing = np.asarray(forcing)
    if not sites or forcing.shape != (len(sites), len(times), 2):
        raise ValueError("Expected nonempty forcing array [site,time,2]")
    _validate_forcing(forcing)

    model_id = restart.model_digest(_shared_model(model_path)).hex()
    with _staged_realization(root, selectors) as stage:
        stamps = times.strftime("%Y-%m-%d %H:%M:%S")
        for i, (name, attrs) in enumerate(sites.items()):
            config = {
                "basin_id": name,
                "train_cfg_file": str(model_path),
                "model_sha256": model_id,
                "start_time": stamps[0],
                "hours": len(times),
                **attrs,
            }
            with (stage / "bmi" / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(config, stream, indent=2)
            # Explicit units override ngen's default mass/area metadata for APCP.
            pd.DataFrame(
                {
                    "Time": stamps,
                    "APCP_surface[mm h-1]": forcing[i, :, 0],
                    "TMP_2maboveground[K]": forcing[i, :, 1],
                }
            ).to_csv(
                stage / "forcing" / f"{name}.csv",
                index=False,
                mode="x",
                lineterminator="\n",
            )

        params = {
            "model_type_name": "NeuralNgen",
            "python_type": "neuralngen.distributed.bmi.CatchmentBMI",
            "init_config": str(root / "bmi" / "{{id}}.json"),
            "fixed_time_step": True,
            "allow_exceed_end_time": False,
            # HY_CatchmentArea converts main depth to flow using the fabric area.
            "main_output_variable": DEPTH,
            "variables_names_map": {
                PRECIPITATION: "APCP_surface",
                TEMPERATURE: "TMP_2maboveground",
            },
            "output_variables": [DEPTH, DISCHARGE],
        }
        realization = {
            "global": {
                "formulations": [{"name": "bmi_python", "params": params}],
                "forcing": {
                    "provider": "CsvPerFeature",
                    "path": str(root / "forcing"),
                    "file_pattern": r"^{{id}}[.]csv$",
                },
            },
            "time": {
                "start_time": stamps[0],
                "end_time": stamps[-1],
                "output_interval": _HOUR,
            },
            "output": {"root": str(root / "outputs"), "precision": 15},
        }
        with (stage / "realization.json").open("x", encoding="utf-8") as stream:
            json.dump(realization, stream, indent=2)
    return root / "realization.json"
