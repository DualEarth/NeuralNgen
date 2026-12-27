"""Validate clocks and field names before normalizing data from any provider."""

import csv
import re
from contextlib import contextmanager

import pandas as pd

# Require an explicit calendar date. Pandas otherwise supplies today's date
# for time-only values and normalizes malformed offsets such as +00:60.
_ISO_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[ T](?:[01][0-9]|2[0-3])(?::[0-5][0-9](?::00(?:\.0+)?)?)?"
    r"(?:Z| UTC|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?)?"
)


# pandas 2 infers one format from the first element. Validate each label
# against the provider's grammar first, then parse the whole block at once.
_MIXED_DATES = "mixed" if int(pd.__version__.split(".")[0]) >= 2 else None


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
        for label in labels:
            if not isinstance(label, str) or not _ISO_TIME.fullmatch(label):
                raise ValueError(
                    f"Expected an ISO date and valid UTC hour, got {label!r}"
                )
        times = pd.to_datetime(labels, utc=True, format=_MIXED_DATES).tz_convert(None)
    if times.hasnans or not times.equals(times.floor("h")):
        raise ValueError("Every time must be a whole UTC hour")
    return times if positions is None else times.take(positions)


def _continuous(index):
    if len(index) < 2 or not ((index[1:] - index[:-1]) == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected continuous hourly forcings")


@contextmanager
def _csv_rows(path):
    """Check text before projection, using the same compression as read_csv."""

    # Python 3.11+ accepts NUL in a field. The pandas C parser can silently
    # consume just the prefix, for example changing 1\x00.5 to 1.
    def checked_lines(stream):
        for number, line in enumerate(stream, 1):
            if "\x00" in line:
                raise ValueError(f"NUL in CSV line {number} in {path}")
            yield line

    with pd.io.common.get_handle(
        path, "r", encoding="utf-8-sig", compression="infer"
    ) as handles:
        rows = csv.reader(checked_lines(handles.handle), strict=True)
        try:
            yield rows
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV row {rows.line_num} in {path}") from exc


def _csv_fields(path, expected):
    # pandas can rename duplicate headers or ignore surplus fields when
    # projecting usecols. A missing trailing field can also look like a
    # missing observation. Check widths before interpreting any numbers.
    with _csv_rows(path) as rows:
        header = next(rows, [])
        if not header:
            raise ValueError(f"Missing CSV header in {path}")
        repeated = {key for key in expected if header.count(key) > 1}
        if repeated:
            raise ValueError(f"Duplicate CSV columns {sorted(repeated)} in {path}")
        for row in rows:
            if row and len(row) != len(header):
                raise ValueError(f"Malformed CSV row {rows.line_num} in {path}")
    return set(header)
