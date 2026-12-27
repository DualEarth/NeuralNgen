"""Prepend training history to the existing OWP snow source cases.

The source cases and the holdout calendar on disk remain unchanged. The only
weather replacements are before December 2008. A replacement also removes that
hour from the training targets. Absent gauge labels never stop recurrent state.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed._inputs import _hours
from neuralngen.distributed.camels import _hourly
from neuralngen.distributed.data import Study, _gauges, _load_domain, _manifest
from neuralngen.distributed.owp import DYNAMIC_INPUTS

START = "2000-10-01"
FIT = "2001-10-01"
HOLDOUT_STOP = "2013-10-01"
ORIGINAL = ("2008-12-01", "2009-01-01", "2011-10-01", "2012-10-01")


def repair_history(weather, alternate):
    """Use the same station, feature and UTC hour at isolated pre-2008 gaps."""
    if not weather.index.equals(alternate.index) or list(weather.columns) != list(
        DYNAMIC_INPUTS
    ):
        raise ValueError("Historical AORC and NLDAS records must be aligned")
    if len(weather) == 0 or weather.index.max() >= pd.Timestamp(ORIGINAL[0]):
        raise ValueError("Replacements are limited to the historical prefix")
    x = weather.to_numpy(dtype=np.float64, copy=True)
    holes = np.isnan(x)
    if holes.sum() > 120:
        raise ValueError(
            "Historical weather gap exceeds 120 feature values per station"
        )
    y = alternate.loc[:, ["total_precipitation", "temperature"]].to_numpy(
        dtype=np.float64, copy=True
    )
    # Local CAMELS NLDAS stores total precipitation in mm per hour and air
    # temperature in degC. Only the latter needs conversion for OWP.
    y[:, 1] += 273.15
    x[holes] = y[holes]
    if not np.isfinite(x).all() or (x[:, 0] < 0).any() or (x[:, 1] <= 0).any():
        raise ValueError("Missing or invalid historical weather after replacement")
    replacements = [
        {
            "utc": weather.index[i].isoformat() + "Z",
            "feature": DYNAMIC_INPUTS[j],
            "value": float(x[i, j]),
        }
        for i, j in zip(*np.nonzero(holes))
    ]
    return torch.from_numpy(x), torch.from_numpy(holes.any(axis=1)), replacements


def _alternate(path, gauge, times):
    """Read only two weather variables at one station, keeping UTC alignment."""
    from netCDF4 import Dataset, date2num

    with Dataset(path) as ds:
        matches = np.flatnonzero(ds["basin"][:].astype(str) == gauge)
        if len(matches) != 1:
            raise ValueError(f"Need one NLDAS weather record for {gauge}")
        date = ds["date"]
        units = date.units
        if not units.startswith("hours since "):
            raise ValueError("Expected hourly NLDAS dates")
        first = date2num(times[0].to_pydatetime(), units, calendar=date.calendar)
        raw = np.asarray(date[:].filled(np.iinfo(np.int64).min))
        a = int(np.searchsorted(raw, first))
        b = a + len(times)
        if not np.array_equal(raw[a:b], first + np.arange(len(times))):
            raise ValueError("Incomplete NLDAS clock in OWP historical extension")
        values = {}
        for k in ("total_precipitation", "temperature"):
            if ds[k].dimensions != ("basin", "date"):
                raise ValueError(f"Unexpected NLDAS dimensions for {k}")
            values[k] = ds[k][int(matches[0]), a:b].filled(np.nan)
        return pd.DataFrame(values, index=times)


def _prefix(source):
    weather = _hourly(source.weather, "time", *DYNAMIC_INPUTS, times=source.times)
    backup = source.data_dir / "hourly" / "usgs-streamflow-nldas_hourly.nc"
    alternate = pd.DataFrame(
        index=source.times, columns=["total_precipitation", "temperature"]
    )
    if weather.isna().any().any():
        alternate = _alternate(backup, source.gauge_id, source.times)
    x, mask, changes = repair_history(weather, alternate)
    observed, _ = source.observations()
    observed[:, mask] = torch.nan
    return (
        x,
        observed,
        {
            "start": START,
            "backup": str(backup) if changes else None,
            "replacements": changes,
        },
    )


def case_clock(cfg, *, holdout=False):
    """Check UTC boundaries from metadata before any forcing values are read."""
    raw = cfg.get("camels_hourly", {})
    dates = _hours(
        [
            raw.get("start"),
            cfg.get("train_start"),
            cfg.get("validation_start"),
            cfg.get("test_start"),
            raw.get("stop"),
        ]
    )
    if list(dates[:4]) != list(pd.to_datetime(list(ORIGINAL))) or dates[4] <= dates[3]:
        raise ValueError("Expected the original OWP hourly calendar")
    if holdout and dates[4] != pd.Timestamp(HOLDOUT_STOP):
        raise ValueError("Expected a complete OWP holdout year")
    return dates


def load_archive(path):
    """Build just the source warm-up, learning and validation intervals.

    Keep the cut-off timestamp as a single, masked Study.test placeholder.
    No test period weather or streamflow values enter the source tensors.
    """
    cfg, root = _manifest(path)
    raw = cfg.get("camels_hourly", {})
    dates = case_clock(cfg)
    case = {**cfg, "camels_hourly": {**raw, "stop": cfg["test_start"]}}
    base, original = _load_domain(case, root)
    observed, metadata = original.observations()
    gauges = _gauges(base.network, {cfg["outlet"]}, cfg["outlet"])
    before = pd.date_range(START, dates[0], freq="h", inclusive="left")
    x, y, history = _prefix(replace(original, times=before))
    hours = before.append(base.times).append(dates[3:4])
    cutoff = len(hours) - 1
    forcing = torch.cat([x, base.forcing[0], base.forcing[0, -1:]]).expand(
        len(base.network), -1, -1
    )
    return Study(
        domain=replace(base, times=hours, forcing=forcing),
        gauges=gauges,
        observed=torch.cat([y, observed, observed.new_full((1, 1), torch.nan)], dim=1),
        train=slice(hours.get_loc(pd.Timestamp(FIT)), hours.get_loc(dates[2])),
        validation=slice(hours.get_loc(dates[2]), cutoff),
        test=slice(cutoff, cutoff + 1),
        camels_source={**metadata, "history": history},
    )
