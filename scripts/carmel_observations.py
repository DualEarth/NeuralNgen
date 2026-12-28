"""Build hourly Carmel River observations from the USGS continuous API.

Run python scripts/carmel_observations.py to populate /data/ngen/carmel.
The UTC start is inclusive and the stop is exclusive. Existing cached responses
are reused so the same observations can be reproduced without network access.
"""

import argparse
import gzip
import hashlib
import json
import time
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

# The lower station lies on the main stem above the tributary at nex-3326501.
GAUGES = {"11143200": "nex-3326496", "11143250": "wb-3326500"}
API = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"
CFS_TO_CMS = 0.3048**3
# The USGS series can mix whole seconds and fractional seconds in one page.
# pandas 1.x accepted mixed ISO timestamps before the named parser existed.
_ISO_TIMES = "ISO8601" if int(pd.__version__.split(".")[0]) >= 2 else None


# A regional collection can request several stations at once. All download
# threads share the server's cooldown even when a single station reaches it.
_request_lock = Lock()
_resume_at = 0.0
_request_spacing = 0.0
# During the regional collection, a depleted anonymous quota recovered at
# approximately one response per 24 seconds. Leave a margin after HTTP 429.
_RECOVERY_SECONDS = 25.0


def _pause_for_limit(header):
    global _resume_at, _request_spacing
    try:
        delay = int(header)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(header).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            delay = 60
    with _request_lock:
        _resume_at = max(_resume_at, time.monotonic() + max(delay, 0) + 1)
        _request_spacing = _RECOVERY_SECONDS
    print(f"USGS request limit. Waiting at least {max(delay, 0):.0f} s.", flush=True)


def _wait_for_usgs():
    global _resume_at
    while True:
        with _request_lock:
            now = time.monotonic()
            delay = _resume_at - now
            if delay <= 0:
                # Reserve one slot before releasing the lock. Threads that
                # woke at the same time must recheck the shared deadline.
                _resume_at = now + _request_spacing
                return
        time.sleep(delay)


def _download(url):
    request = Request(url, headers={"Accept-Encoding": "gzip"})
    for attempt in range(3):
        _wait_for_usgs()
        try:
            with urlopen(request, timeout=100) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    return gzip.decompress(raw)
                return raw
        except (OSError, EOFError) as exc:
            if isinstance(exc, HTTPError) and exc.code == 429:
                _pause_for_limit((exc.headers or {}).get("Retry-After"))
                if attempt == 2:
                    raise
                continue
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def _hourly(document, gauge, start, stop, *, selected_stop=None):
    """Require four approved, unqualified quarter-hour samples per UTC hour."""
    features = document["features"]
    if (
        not features
        or document["numberReturned"] != len(features)
        or any(link["rel"] == "next" for link in document["links"])
    ):
        raise ValueError(f"Empty or incomplete USGS response for {gauge}")
    frame = pd.DataFrame([f["properties"] for f in features])
    expected = {
        "monitoring_location_id": "USGS-" + gauge,
        "parameter_code": "00060",
        "statistic_id": "00011",
        "unit_of_measure": "ft^3/s",
    }
    for key, value in expected.items():
        if not (frame[key] == value).all():
            raise ValueError(f"Unexpected {key} for {gauge}")
    if frame.time_series_id.isna().any() or frame.time_series_id.nunique() != 1:
        raise ValueError(f"Ambiguous discharge series for {gauge}")
    series_id = frame.time_series_id.iloc[0]
    if not frame.time.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
        raise ValueError("Expected explicit UTC offsets")
    frame.index = pd.to_datetime(frame.time, utc=True, format=_ISO_TIMES)
    begin = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(stop, tz="UTC")
    if (
        not frame.index.is_unique
        or not ((frame.index >= begin) & (frame.index < end)).all()
    ):
        raise ValueError(f"Duplicate or out-of-range timestamps for {gauge}")
    if selected_stop is not None:
        end = min(end, pd.Timestamp(selected_stop, tz="UTC"))
        frame = frame[frame.index < end]
    grid = pd.date_range(begin, end, freq="15min", inclusive="left")
    # There are isolated readings at e.g. :41 during telemetry gaps. Never
    # round a reading into a missing slot or overweight an extra sample.
    on_grid = frame.index.isin(grid)

    flow = pd.to_numeric(frame.value, errors="coerce")
    approved = frame.approval_status == "Approved"
    usable = approved & frame.qualifier.isna() & np.isfinite(flow) & (flow >= 0)
    # Mean over [t,t+1h) matches the interval-start forcing. Any missing
    # sample propagates through the mean, including a missing :45 reading.
    samples = flow.where(usable).reindex(grid).to_numpy(dtype=np.float64)
    values = samples.reshape(-1, 4).mean(axis=1) * CFS_TO_CMS
    series = pd.Series(values, index=grid[::4])
    return series, {
        "time_series_id": series_id,
        "response_samples": len(features),
        "selected_samples": len(frame),
        "off_grid_samples": int((~on_grid).sum()),
        "missing_samples": len(grid) - int(on_grid.sum()),
        "approved_samples": int(approved.sum()),
        "qualified_samples": int(frame.qualifier.notna().sum()),
        "usable_samples": int((usable & on_grid).sum()),
        "complete_hours": int(series.count()),
    }


def _station(root, gauge, start, stop):
    pieces, records = [], []
    # Some gauges change to five-minute telemetry, exceeding the annual
    # page limit. Four months fit on one page at either sampling interval.
    months = 12
    while start < stop:
        short_end = (pd.Timestamp(start) + pd.DateOffset(months=4)).date()
        if (root / "raw_usgs" / f"{gauge}_{start}_{short_end}.json.gz").is_file():
            months = 4
        request_end = (pd.Timestamp(start) + pd.DateOffset(months=months)).date()
        end = min(stop, request_end)
        # Reuse a complete cached year even for a shorter final request.
        if (root / "raw_usgs" / f"{gauge}_{start}_{request_end}.json.gz").is_file():
            end = request_end
        url = (
            f"{API}?monitoring_location_id=USGS-{gauge}&parameter_code=00060"
            f"&datetime={start}T00:00:00Z%2F{end - timedelta(days=1)}T23:59:59Z"
            "&limit=50000&f=json"
        )
        path = root / "raw_usgs" / f"{gauge}_{start}_{end}.json.gz"
        cached = path.is_file()
        raw = gzip.decompress(path.read_bytes()) if cached else _download(url)
        document = json.loads(raw)
        if (
            months == 12
            and end > short_end
            and any(link["rel"] == "next" for link in document["links"])
        ):
            months = 4
            continue
        series, record = _hourly(document, gauge, start, end, selected_stop=stop)
        if not cached:
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                staged.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
                staged.replace(path)
        records.append(
            dict(
                record,
                url=url,
                response_utc=document["timeStamp"],
                raw_file=str(path.relative_to(root)),
                response_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
        pieces.append(series)
        start = end
    if len({r["time_series_id"] for r in records}) != 1:
        raise ValueError(f"Discharge series changed for {gauge}")
    hourly = pd.concat(pieces, verify_integrity=True)
    if hourly.count() == 0:
        raise ValueError(f"No complete approved hours for {gauge}")
    return hourly, {
        "hours": len(hourly),
        "complete_hours": int(hourly.count()),
        "missing_hours": int(hourly.isna().sum()),
        "longest_gap_hours": int(
            hourly.isna().groupby(hourly.notna().cumsum()).sum().max()
        ),
        "sources": records,
    }


def prepare(root, start, stop, *, gauges=GAUGES):
    if start >= stop:
        raise ValueError("Expected start before exclusive stop")
    # Staged writes must replace the data files, leaving legacy run links intact.
    outputs = ("observations.csv", "observations.json")
    if any((root / name).is_symlink() for name in outputs):
        target = (root / "observations.csv").resolve().parent
        if any((root / name).resolve() != target / name for name in outputs):
            raise ValueError("Observation links must point to one data directory")
        root = target
    (root / "raw_usgs").mkdir(parents=True, exist_ok=True)
    report = {
        "start_utc": str(start),
        "stop_exclusive_utc": str(stop),
        "parameter_code": "00060",
        "input_units": "ft^3/s",
        "output_units": "m^3/s",
        "conversion": CFS_TO_CMS,
        "aggregation": (
            "Mean of four approved, unqualified 15-minute samples per UTC hour. "
            "Hour-start label. Ignore off-grid readings and leave incomplete hours blank."
        ),
        "gauges": {},
    }
    rows = []
    for gauge, location in gauges.items():
        q, details = _station(root, gauge, start, stop)
        report["gauges"][gauge] = {"location_id": location, **details}
        print(f"{gauge} at {location} has {q.count()} complete hours of {len(q)}")
        rows.append(
            pd.DataFrame(
                {"time": q.index, "location_id": location, "discharge_m3s": q.values}
            )
        )
    with TemporaryDirectory(dir=root) as tmp:
        observations = Path(tmp) / "observations.csv"
        frame = pd.concat(rows).sort_values(["time", "location_id"])
        frame.to_csv(observations, date_format="%Y-%m-%dT%H:%M:%SZ", index=False)
        report["csv_sha256"] = hashlib.sha256(observations.read_bytes()).hexdigest()
        summary = Path(tmp) / "observations.json"
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        observations.replace(root / observations.name)
        summary.replace(root / summary.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path("/data/ngen/carmel")
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2018, 9, 1))
    parser.add_argument("--stop", type=date.fromisoformat, default=date(2024, 6, 1))
    args = parser.parse_args()
    prepare(args.directory, args.start, args.stop)
