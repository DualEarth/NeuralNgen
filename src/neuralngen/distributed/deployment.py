"""Replay local, hourly NextGen catchment CSVs through the channel network."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np
import pandas as pd
import torch

from .data import RoutingDomain, _hours
from .routing import ChannelState, Routed, SaintVenant

_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.0+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
)
_FIELDS = (
    "Time Step",
    "Time",
    "land_surface_water__runoff_depth",
    "land_surface_water__runoff_volume_flux",
)
# Version, network and runoff digests, native start, exclusive end and next
# UTC hour (integer hours since Unix epoch). Followed by depth, velocity and
# SHA-256 of everything preceding the checksum. Arrays are little-endian f64.
_HEADER = struct.Struct("<4s32s32sqqq")
_VERSION = b"NCR4"
_DIGEST = hashlib.sha256().digest_size


@dataclass(frozen=True)
class ReplayBlock:
    """One contiguous set of UTC interval starts and channel predictions."""

    times: pd.DatetimeIndex
    local_mm_h: torch.Tensor
    result: Routed
    _checkpoint: bytes = field(repr=False)

    def save(self, path: str | Path) -> None:
        """Publish a fresh channel restart after the last interval of this block."""
        target = Path(path)
        # A concurrent reader sees a complete file. Linking fails if the target
        # already exists, including when it points at a previous experiment.
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / "channel"
            staged.write_bytes(self._checkpoint)
            os.link(staged, target)


def _stamp(stream):
    s = os.fstat(stream.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _utc(value):
    # Native timestamps are unzoned UTC. Accept explicit offsets as well.
    # Python's datetime parser silently truncates fractional nanoseconds.
    if not _TIME.fullmatch(value):
        raise ValueError("Malformed or misaligned native timestamp")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


class _CatchmentFile:
    """Read one block, keeping only a seek position between blocks."""

    def __init__(self, root, name, area):
        if Path(name).name != name or "\\" in name or name in (".", ".."):
            raise ValueError(f"Unsafe divide identifier {name!r}")
        self.path = root / f"{name}.csv"
        self.area = float(area)
        self.position = 0
        self.stamp = None

    def read(self, start, dates, last, column):
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with self.path.open("r", encoding="utf-8-sig", newline="") as stream:
            now = _stamp(stream)
            if self.stamp is not None and self.stamp != now:
                raise ValueError(f"Native file changed during replay: {self.path}")
            self.stamp = now
            stream.seek(self.position)
            # Iteration through readline preserves tell() for text seek cookies.
            rows = csv.reader(iter(stream.readline, ""), strict=True)
            try:
                if not self.position:
                    header = next(rows, [])
                    if len(set(header)) != len(header) or not set(_FIELDS) <= set(
                        header
                    ):
                        raise ValueError("Missing or duplicate native CSV columns")
                    self.width = len(header)
                    self.indices = tuple(header.index(k) for k in _FIELDS)
                step, time, depth, flow = self.indices
                for j, date in enumerate(dates):
                    row = next(rows, [])
                    if (
                        len(row) != self.width
                        or row[step] != str(start + j)
                        or _utc(row[time]) != date
                    ):
                        raise ValueError("Incomplete or misaligned native output")
                    m, q = float(row[depth]), float(row[flow])
                    mm = m * 1000
                    if not math.isfinite(mm) or not math.isfinite(q) or min(mm, q) < 0:
                        raise ValueError("Invalid native runoff")
                    if not math.isclose(
                        mm * self.area / 3.6, q, rel_tol=1e-6, abs_tol=1e-10
                    ):
                        raise ValueError(
                            "Native depth and discharge disagree with local area"
                        )
                    column[j] = mm
                if last and next(rows, None) is not None:
                    raise ValueError("Extra or misaligned native output")
            except (ValueError, OverflowError, csv.Error) as exc:
                raise ValueError(f"{self.path}, line {rows.line_num}: {exc}") from exc
            self.position = stream.tell()
            if self.stamp != _stamp(stream):
                raise ValueError(f"Native file changed during replay: {self.path}")


def _native_blocks(domain, outputs, hours, split=0):
    if not len(domain.times):
        raise ValueError("Empty native run")
    if type(hours) is not int or hours <= 0:
        raise ValueError("hours_per_chunk must be a positive integer")
    net = domain.network
    files = [
        _CatchmentFile(Path(outputs), name, area)
        for name, area in zip(net.divide_ids, net.area_km2)
    ]
    origin = _hours(domain.times[:1])[0]
    start = 0
    while start < len(domain.times):
        stop = min(start + hours, split if start < split else len(domain.times))
        times = _hours(domain.times[start:stop])
        expected = pd.date_range(
            origin + pd.Timedelta(hours=start), periods=stop - start, freq="h"
        )
        if not (times == expected).all():
            raise ValueError("Expected a continuous hourly UTC domain clock")
        dates = times.to_pydatetime()
        # Time-major storage also gives the prefix digest a chunk-independent order.
        values = np.empty((len(times), len(files)), dtype=np.float64)
        for i, source in enumerate(files):
            source.read(start, dates, stop == len(domain.times), values[:, i])
        if start == 0 and len({source.stamp[:2] for source in files}) != len(files):
            raise ValueError("Duplicate native catchment file")
        yield stop, times, values
        start = stop


def load_bmi_runoff(domain: RoutingDomain, outputs):
    """Materialize checked local depths in mm/h for the complete native run.

    Native nexus files aggregate laterals. Reading them here would lose the
    source reach assignment and double count water at confluences.
    """
    _, _, values = next(_native_blocks(domain, outputs, len(domain.times)))
    return torch.from_numpy(values.T)


def _channels(network):
    with torch.device("cpu"):
        return SaintVenant(network), torch.tensor(network.area_km2, dtype=torch.double)[
            :, None
        ]


@torch.no_grad()
def route_native(domain, outputs):
    """Route a complete native run from dry storage and return all results."""
    local = load_bmi_runoff(domain, outputs)
    solver, area = _channels(domain.network)
    result = solver(local * area / 3.6)
    return local, result


def _network_digest(net, solver):
    fingerprint = hashlib.sha256()
    for i, name in enumerate(net.divide_ids):
        row = [name, net.reach_ids[i], net.nexus_ids[i], int(net.downstream[i])]
        row.extend(
            float(field[i])
            for field in (
                net.area_km2,
                net.length_m,
                net.width_m,
                net.slope,
                net.manning_n,
            )
        )
        fingerprint.update(json.dumps(row, allow_nan=False).encode())
    fingerprint.update(
        struct.pack("<ddd", solver.gravity, solver.courant, solver.dry_depth)
    )
    if solver.compound:
        for vector in (solver.bank, solver.top, solver.full_width, solver.overbank_n):
            fingerprint.update(vector.numpy().astype("<f8", copy=False))
    fingerprint.update(solver.dx.numpy().astype("<f8", copy=False))
    return fingerprint.digest()


def _restore(path, identity, solver, start, end):
    cells = solver.dx.numel()
    size = _HEADER.size + 2 * cells * 8 + _DIGEST
    with Path(path).open("rb") as stream:
        record = stream.read(size + 1)
    if (
        len(record) != size
        or hashlib.sha256(record[:-_DIGEST]).digest() != record[-_DIGEST:]
    ):
        raise ValueError("Channel checkpoint size or checksum mismatch")
    version, network, prefix, first, last, following = _HEADER.unpack_from(record)
    if version != _VERSION or identity != network:
        raise ValueError("Incompatible channel checkpoint version, network or geometry")
    if not first < following <= last:
        raise ValueError("Invalid channel checkpoint clock")
    if following == start:
        skip = 0
    elif (first, last) == (start, end) and following < end:
        skip = following - first
    else:
        raise ValueError(
            "Expected the next contiguous UTC hour or the same unfinished native window"
        )
    vectors = np.frombuffer(record, "<f8", count=2 * cells, offset=_HEADER.size)
    h, u = torch.from_numpy(vectors.astype(np.float64)).reshape(2, cells)
    if not np.isfinite(vectors).all() or (h < 0).any() or (u[solver.outlet] < 0).any():
        raise ValueError("Invalid channel checkpoint state")
    return ChannelState(h, u), skip, prefix


def replay_native(
    domain: RoutingDomain,
    outputs: str | Path,
    *,
    hours_per_chunk: int = 168,
    resume: str | Path | None = None,
) -> Iterator[ReplayBlock]:
    """Stream checked native CSVs through one CPU channel solver.

    Call block.save(path) after committing a block's output. Resume either
    within the same native run or at the first hour of a new contiguous run.
    The former re-reads and verifies the completed runoff prefix, without
    rerouting it. The latter requires a fresh Time Step series starting at 0.
    Keep source files immutable. Validation is incremental, so consume the
    iterator to verify the full window. Only network and times are consulted.
    """
    if not len(domain.times):
        raise ValueError("Empty native run")
    first = _hours(domain.times[:1])[0].value // 3_600_000_000_000
    end = first + len(domain.times)
    net = domain.network
    solver, area = _channels(net)
    identity = _network_digest(net, solver)
    state, skip, expected = None, 0, None
    if resume is not None:
        state, skip, expected = _restore(resume, identity, solver, first, end)
    prefix = hashlib.sha256()
    for stop, times, values in _native_blocks(domain, outputs, hours_per_chunk, skip):
        prefix.update(values.astype("<f8", copy=False))
        if stop <= skip:
            if stop == skip and prefix.digest() != expected:
                raise ValueError("Native runoff prefix differs from channel checkpoint")
            continue
        local = torch.from_numpy(values.T)
        with torch.no_grad():
            result = solver(local * area / 3.6, state)
        header = _HEADER.pack(
            _VERSION, identity, prefix.digest(), first, end, first + stop
        )
        body = b"".join(
            t.numpy().astype("<f8", copy=False).tobytes() for t in result.state
        )
        payload = header + body
        # Neither the caller's in-place edits nor a subsequent step can alter
        # this restart or contaminate the next interval's live channel state.
        state = ChannelState(*(t.clone() for t in result.state))
        yield ReplayBlock(
            times, local, result, payload + hashlib.sha256(payload).digest()
        )
