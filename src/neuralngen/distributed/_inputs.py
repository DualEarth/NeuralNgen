"""Validate clocks and field names before normalizing data from any provider."""

import re

import pandas as pd

# Require an explicit calendar date. Pandas otherwise supplies today's date
# for time-only values and normalizes malformed offsets such as +00:60.
_ISO_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[ T](?:[01][0-9]|2[0-3])(?::[0-5][0-9](?::00(?:\.0+)?)?)?"
    r"(?:Z| UTC|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?)?"
)


def _hours(dates):
    """Unzoned strings follow the NextGen UTC convention."""
    if isinstance(dates, pd.DatetimeIndex):
        times = dates.tz_convert(None) if dates.tz is not None else dates
        positions = None
    else:
        # Parse each distinct label once across all sites. Explicit offsets
        # and unzoned labels may coexist, including daylight saving changes.
        positions, labels = pd.Index(dates).factorize()
        if (positions < 0).any():
            raise ValueError("Missing timestamp")
        parsed = []
        for label in labels:
            if not isinstance(label, str) or not _ISO_TIME.fullmatch(label):
                raise ValueError(
                    f"Expected an ISO date and valid UTC hour, got {label!r}"
                )
            parsed.append(pd.Timestamp(label))
        times = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True)).tz_convert(None)
    if times.hasnans or not times.equals(times.floor("h")):
        raise ValueError("Every time must be a whole UTC hour")
    return times if positions is None else times.take(positions)


def _continuous(index):
    if len(index) < 2 or not ((index[1:] - index[:-1]) == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected continuous hourly forcings")


def _csv_fields(path, expected):
    # pandas silently appends .1, .2, ... to repeated header names. Inspect
    # the unmodified header before selecting the columns used for training.
    header = pd.read_csv(
        path, header=None, nrows=1, dtype=str, keep_default_na=False
    ).iloc[0]
    repeated = set(header[header.duplicated()]).intersection(expected)
    if repeated:
        raise ValueError(f"Duplicate CSV columns {sorted(repeated)} in {path}")
    return set(header)
