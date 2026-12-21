"""Load hourly NGIAB NetCDF by exact divide ID, with no gap interpolation."""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
import pandas as pd

from .fabric import _valid_id, _validated_ids
from .owp import DYNAMIC_INPUTS


def _variable(ds, name):
    if name not in ds.variables:
        raise ValueError(f"Missing NetCDF variable {name}")
    return ds.variables[name]


def _row_indices(var, divide_ids):
    if len(var.dimensions) != 1 or var.dimensions[0] == "time":
        raise ValueError("Expected a one-dimensional ids string variable")
    values = var[:].tolist()
    if not all(map(_valid_id, values)) or len(set(values)) != len(values):
        raise ValueError("Expected unique nonempty NetCDF ids")
    indices = {key: i for i, key in enumerate(values)}
    divide_ids = _validated_ids(divide_ids)
    missing = set(divide_ids) - indices.keys()
    if missing:
        raise ValueError(
            f"Missing forcing data for {len(missing)} divides including {min(missing)}"
        )
    return [indices[key] for key in divide_ids]


def _unpack(var, key):
    """Apply packed-domain masks before arithmetic in the model's precision."""
    scale = getattr(var, "scale_factor", 1)
    offset = getattr(var, "add_offset", 0)
    if not all(
        np.ndim(v) == 0 and np.asarray(v).dtype.kind in "iuf" and np.isfinite(v)
        for v in (scale, offset)
    ):
        raise ValueError(f"Invalid scale_factor or add_offset in {var.name}")

    # netCDF4's implicit multiplication can overflow a packed integer or
    # round a timestamp, even with identity scale and offset. Leave its
    # fill, missing_value and valid_range masking enabled.
    unsigned = np.dtype(var.dtype).kind == "i" and getattr(var, "_Unsigned", "") in (
        "true",
        "True",
    )
    var.set_auto_scale(unsigned)
    with np.errstate(over="ignore", invalid="ignore"):
        data = var[key]
    if np.ma.is_masked(data) or data.dtype.kind not in "iuf":
        raise ValueError(f"Missing or nonfinite values in {var.name}")
    data = np.asarray(data)
    if unsigned and ("scale_factor" in var.ncattrs() or "add_offset" in var.ncattrs()):
        # This legacy convention applies unsigned *mask* interpretation
        # only with autoscaling on. Fetch its raw bits after checking masks.
        var.set_auto_scale(False)
        raw = np.asarray(var[key])
        data = raw.view(f"{raw.dtype.byteorder}u{raw.itemsize}")
    if scale == 1 and offset == 0:
        return data

    if var.name == "Time" and data.dtype.kind in "iu":
        low, high = int(data.min(initial=0)), int(data.max(initial=0))
        if int(scale) == scale and int(offset) == offset:
            # Integer nanoseconds reach beyond float64's exact range.
            factor, bias = int(scale), int(offset)
            bounds = (
                low,
                high,
                factor,
                bias,
                low * factor,
                high * factor,
                low * factor + bias,
                high * factor + bias,
            )
            if min(bounds) < -(2**63) or max(bounds) >= 2**63:
                raise ValueError("Packed Time outside int64 range")
            return data.astype(np.int64) * factor + bias
        if (
            max(abs(low), abs(high)) * max(1, abs(float(scale))) + abs(float(offset))
            >= 2**53
        ):
            raise ValueError("Cannot decode fractional packed Time exactly")
    with np.errstate(over="ignore", invalid="ignore"):
        return data.astype(np.float64) * float(scale) + float(offset)


def _data(var, rows, dim, hours=slice(None)):
    if var.dimensions == (dim, "time"):
        data = _unpack(var, (rows, hours))
    elif var.dimensions == ("time", dim):
        data = _unpack(var, (hours, rows)).T
    elif var.dimensions == ("time",) and var.name == "Time":
        data = _unpack(var, hours)[None, :]
    else:
        raise ValueError(f"Unexpected {var.name} dimensions {var.dimensions}")
    if not np.isfinite(data).all():
        raise ValueError(f"Missing or nonfinite values in {var.name}")
    return data


def _epoch(value):
    # Match ngen's NetCDFPerFeatureDataProvider::parse_epoch. Avoid the
    # moving two-digit year cutoff and host-dependent timezone guesses.
    match = re.fullmatch(
        r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/(?:\d{4}|\d{2}))"
        r"(?:(?:T|\s+)(\d{1,2}:\d{2}(?::\d{2}(?:\.0+)?)?))?"
        r"\s*(Z|UTC|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)?",
        str(value).strip(),
    )
    if not match:
        raise ValueError(f"Invalid NetCDF Time epoch {value!r}")
    day, clock, zone = match.groups()
    if "/" in day:
        fmt = "%m/%d/%y" if len(day.split("/")[-1]) == 2 else "%m/%d/%Y"
        day = datetime.strptime(day, fmt).date().isoformat()
    if zone in (None, "Z", "UTC"):
        zone = ""
    return pd.to_datetime(f"{day} {clock or '00:00'}{zone}", utc=True).tz_localize(None)


def _time_index(var, ticks):
    # NGIAB uses Unix seconds. Older ngen fixtures use Unix nanoseconds.
    unit, _, epoch = str(getattr(var, "units", "")).strip().partition(" since ")
    unit = {
        "seconds": "s",
        "second": "s",
        "hours": "h",
        "hour": "h",
        "nanoseconds": "ns",
    }.get(unit, unit)
    if unit not in {"s", "ns", "h"}:
        raise ValueError(f"Unsupported Time units {unit!r}")
    if getattr(var, "calendar", "standard") not in (
        "standard",
        "gregorian",
        "proleptic_gregorian",
    ):
        raise ValueError("Expected Gregorian NetCDF Time")
    origin = epoch or getattr(var, "epoch_start", "1970-01-01")
    start = _epoch(origin)
    # Pandas can reinterpret uint64 overflow as pre-epoch signed offsets.
    if ticks.dtype.kind == "u" and int(ticks.max(initial=0)) >= 2**63:
        raise ValueError("Time outside int64 range")
    times = pd.DatetimeIndex(start + pd.to_timedelta(ticks, unit=unit))
    if (
        times.empty
        or times.hasnans
        or not times.equals(times.floor("h"))
        or not ((times[1:] - times[:-1]) == pd.Timedelta(hours=1)).all()
    ):
        raise ValueError("Expected contiguous hourly UTC timestamps on the hour")
    return times


def _require_units(var, allowed):
    # The ngen AORC provider assigns conventional units when the field's
    # metadata is absent. Explicit incompatible units must never be ignored.
    if "units" not in var.ncattrs():
        return
    units = str(var.units).lower().replace(" ", "").replace("^", "").replace("**", "")
    if units not in allowed:
        raise ValueError(f"Unexpected {var.name} units {var.units!r}")


def _clock(ds, divide_ids):
    ids = _variable(ds, "ids")
    rows = _row_indices(ids, divide_ids)
    time = _variable(ds, "Time")
    reference = _data(time, rows[:1], ids.dimensions[0])[0]
    return _time_index(time, reference), reference, rows


def reference_clock(path, divide_id):
    """Read one reference time axis for external channel replay."""
    from netCDF4 import Dataset

    with Dataset(str(path), "r") as ds:
        return _clock(ds, [divide_id])[0]


def _weather_blocks(ds, rows, reference, *, align=False):
    """Read only selected rows and retained hours, sharing one open dataset."""
    dim = ds["ids"].dimensions[0]
    time = ds["Time"]
    precipitation, temperature = DYNAMIC_INPUTS
    temp = _variable(ds, temperature)
    _require_units(temp, {"k", "kelvin"})
    if precipitation in ds.variables:
        rain = ds.variables[precipitation]
        _require_units(rain, {"mm", "mm/h", "mmh-1", "kgm-2", "kg/m2"})
        factor = 1.0
    else:
        rain = _variable(ds, "precip_rate")
        _require_units(rain, {"mms-1", "mm/s", "kgm-2s-1", "kg/m2/s"})
        factor = 3600.0
    rain_hours = slice(1, None) if align else slice(None)
    temp_hours = slice(None, -1) if align else slice(None)
    for start in range(0, len(rows), 64):
        indices = rows[start : start + 64]
        if time.ndim == 2 and not (_data(time, indices, dim) == reference).all():
            raise ValueError("Mismatched Time rows across requested divides")
        amount = _data(rain, indices, dim, rain_hours).astype(np.float64, copy=False)
        with np.errstate(over="ignore"):
            amount *= factor
        kelvin = _data(temp, indices, dim, temp_hours)
        if not np.isfinite(amount).all() or (amount < 0).any() or (kelvin <= 0).any():
            raise ValueError(
                "Expected finite nonnegative precipitation and positive Kelvin temperature"
            )
        yield slice(start, start + len(indices)), amount, kelvin


def load_forcings(
    path: str | Path, divide_ids: Sequence[str]
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Return timezone-naive UTC and float64 [divide,hour,feature] in OWP order.

    APCP_surface gives hourly water depth in mm or kg/m². If absent,
    precip_rate provides mm/s. TMP_2maboveground must be in Kelvin.
    """
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError("NGIAB forcing files require netCDF4") from exc
    with Dataset(str(path), "r") as ds:
        dates, reference, rows = _clock(ds, divide_ids)
        values = np.empty((len(rows), len(dates), 2), dtype=np.float64)
        for part, rain, temp in _weather_blocks(ds, rows, reference):
            values[part, :, 0] = rain
            values[part, :, 1] = temp
    return dates, values


def align_aorc(
    path: str | Path, divide_ids: Sequence[str], destination: str | Path
) -> Path:
    """Convert verified hour-ending AORC APCP to UTC interval starts.

    For [t,t+1h), pair the accumulation at t+1h with the instantaneous
    temperature at t. Drop the last label because its rainfall is unavailable.
    Use only if the source retains the original AORC timestamp convention.
    Never shift generic NGIAB files implicitly or extrapolate the final hour.
    """
    from netCDF4 import Dataset

    ids = _validated_ids(divide_ids)
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with Dataset(str(path), "r") as raw, TemporaryDirectory(dir=target.parent) as temp:
        _variable(raw, "APCP_surface")
        if getattr(raw, "neuralngen_interval", ""):
            raise ValueError("Input already declares a NeuralNgen interval convention")
        times, reference, rows = _clock(raw, ids)
        if len(times) < 3:
            raise ValueError(
                "Need at least three source hours for two complete intervals"
            )
        staged = Path(temp) / "aligned.nc"
        with Dataset(str(staged), "w") as ds:
            ds.neuralngen_interval = "UTC hour start"
            ds.history = (
                "APCP_surface(t+1h), TMP_2maboveground(t) from hour-ending AORC"
            )
            ds.source = Path(path).name
            ds.createDimension("catchment-id", len(ids))
            ds.createDimension("time", len(times) - 1)
            names = ds.createVariable("ids", str, ("catchment-id",))
            names[:] = np.asarray(ids, dtype=object)
            axis = ds.createVariable("Time", "i8", ("time",))
            axis.units = "seconds since 1970-01-01 00:00:00"
            axis[:] = times[:-1].to_numpy(dtype="datetime64[s]").astype(np.int64)
            fields = []
            for name, unit in zip(DYNAMIC_INPUTS, ("mm", "K")):
                var = ds.createVariable(name, "f8", ("catchment-id", "time"), zlib=True)
                var.units = unit
                fields.append(var)
            for part, rain, kelvin in _weather_blocks(raw, rows, reference, align=True):
                fields[0][part, :] = rain
                fields[1][part, :] = kelvin
        os.link(staged, target)
    return target
