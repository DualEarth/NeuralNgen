"""Share one CAMELS basin's unshifted hourly AORC series across its divides."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.utils.config import Config

from ._inputs import _MIXED_DATES, _csv_rows, _hours
from .fabric import _reader
from .owp import DYNAMIC_INPUTS


def _one(folder, pattern):
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} in {folder}, found {len(paths)}")
    return paths[0]


_HOUR = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T](?:[01][0-9]|2[0-3]):00(?::00)?")


def _hourly(path, clock, *features, times):
    """Check the entire file's structure and clock, decode only requested data."""
    fields = (clock, *features)
    start, end = times[0].to_pydatetime(), times[-1].to_pydatetime()
    with _csv_rows(path) as rows:
        header = next(rows, [])
        for field in fields:
            if header.count(field) != 1:
                raise ValueError(f"Expected exactly one {field} column in {path}")
        position = header.index(clock)
        select = itemgetter(*(header.index(field) for field in fields))

        def records():
            previous = None
            for row in rows:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"Malformed CSV row {rows.line_num} in {path}")
                stamp = row[position]
                if not _HOUR.fullmatch(stamp):
                    raise ValueError(
                        f"Expected naive ISO UTC hour in {path} at row {rows.line_num}"
                    )
                instant = datetime.fromisoformat(stamp)
                if previous is not None and instant <= previous:
                    raise ValueError(
                        f"{path}: expected ordered unique timestamps at row {rows.line_num}"
                    )
                previous = instant
                if start <= instant <= end:
                    yield select(row)
            if previous is None:
                raise ValueError(f"No hourly records in {path}")

        # Bound temporary string storage for multi-decade station files.
        source = records()
        blocks = []
        while True:
            frame = pd.DataFrame.from_records(source, columns=fields, nrows=32768)
            if frame.empty:
                break
            frame.index = pd.to_datetime(frame.pop(clock), format=_MIXED_DATES)
            for name in features:
                values = frame[name]
                frame[name] = pd.to_numeric(
                    values.mask(values.isin(["", "NA", "N/A", "NaN", "nan", "null"]))
                )
            blocks.append(frame)
    if not blocks:
        # Missing observations can be masked. The forcing reader rejects gaps.
        return pd.DataFrame(index=times, columns=features, dtype=np.float64)
    return pd.concat(blocks).reindex(times)


def match_branches(areas, target):
    """Identify the unique set of complete tributaries matching the OWP footprint."""
    if (
        not areas
        or len(areas) > 16
        or any(not math.isfinite(a) or a <= 0 for a in areas.values())
    ):
        raise ValueError("Invalid or excessive number of incident branches")
    matches = [
        faces
        for n in range(1, len(areas) + 1)
        for faces in combinations(sorted(areas), n)
        if math.isclose(
            math.fsum(areas[f] for f in faces), target, rel_tol=1e-6, abs_tol=1e-6
        )
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one unique OWP area match, found {len(matches)}")
    return matches[0]


def _owp_area(data_dir, gauge):
    path = data_dir / "camels_attributes_v2.0" / "camels_owp.txt"
    if path.is_file():
        areas = pd.read_csv(
            path, sep=";", usecols=["gauge_id", "area_sqkm"], dtype={"gauge_id": str}
        )
        match = areas.loc[areas.gauge_id == gauge, "area_sqkm"]
        if len(match) > 1:
            raise ValueError(f"Duplicate CAMELS OWP area for {gauge}")
        if len(match):
            return float(match.iloc[0])
    return None


@dataclass(frozen=True)
class CamelsHourly:
    """The weather grid is half-open [start, stop). Do not shift rain or flow."""

    gauge_id: str
    config: Path
    data_dir: Path
    weather: Path
    times: pd.DatetimeIndex
    owp_area_km2: float | None = None

    @classmethod
    def from_case(cls, case, root):
        source = case["camels_hourly"]
        if not isinstance(source, dict) or set(source) != {
            "config",
            "gauge_id",
            "start",
            "stop",
        }:
            raise ValueError(
                "camels_hourly requires config, gauge_id, start and exclusive stop"
            )
        gauge = source["gauge_id"]
        if not isinstance(gauge, str) or not re.fullmatch("[0-9]{8}", gauge):
            raise ValueError("Expected an eight-digit CAMELS gauge_id string")
        start, stop = _hours([source["start"], source["stop"]])
        if stop - start < pd.Timedelta(hours=2):
            raise ValueError("Expected at least two hours before the exclusive stop")
        path = (root / source["config"]).resolve(strict=True)
        cfg = Config(path).as_dict()
        forcings = cfg.get("forcings")
        if (
            cfg.get("dataset") != "hourly_camels_us"
            or not isinstance(forcings, str)
            or not forcings.startswith("aorc_hourly")
            or not isinstance(cfg.get("data_dir"), Path)
            or cfg.get("dynamic_inputs") != list(DYNAMIC_INPUTS)
            or cfg.get("target_variables") != ["QObs(mm/h)"]
        ):
            raise ValueError(
                "Expected hourly CAMELS AORC config with OWP inputs and QObs(mm/h)"
            )
        data_dir = (path.parent / cfg["data_dir"]).resolve(strict=True)
        weather = _one(data_dir / "hourly" / forcings, f"{gauge}_*.csv")
        return cls(
            gauge,
            path,
            data_dir,
            weather,
            pd.date_range(start, stop, freq="h", inclusive="left"),
            _owp_area(data_dir, gauge),
        )

    def check_outlet(self, fabric, outlet, network):
        # Both a reach and the sum of all faces at the receiving nexus can
        # be plausible. Require an explicit choice and check the local OWP
        # polygon crosswalk when available.
        with _reader(fabric) as db:
            rows = db.execute(
                'SELECT DISTINCT id, gage_nex_id, toid FROM "flowpath-attributes" WHERE gage = ?',
                (self.gauge_id,),
            ).fetchall()
            # A verified subset stores the original gauge link and the areas
            # of *all* tributaries at the tagged nexus, including excluded ones.
            branches = None
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='camels_branches'"
            ).fetchone():
                branches = dict(
                    db.execute(
                        "SELECT id, area_km2 FROM camels_branches WHERE toid=?",
                        (outlet,),
                    )
                )
        terminals = {
            (reach, nexus, nexus)
            for reach, nexus, downstream in zip(
                network.reach_ids, network.nexus_ids, network.downstream
            )
            if downstream == -1
        }
        if branches is not None:
            # In v2.2 the tagged reach can be a sibling at the same
            # junction. Check the exact cut without moving the gauge.
            linked = (
                self.owp_area_km2 is not None
                and len(rows) == 1
                and rows[0][1:] == (outlet, outlet)
                and rows[0][0] in branches
                and set(match_branches(branches, self.owp_area_km2))
                == {r for r, nx, _ in terminals if nx == outlet}
            )
        else:
            linked = len(rows) == 1 and rows[0] in terminals and outlet in rows[0][:2]
        if not linked:
            raise ValueError(
                f"Cannot confirm {self.gauge_id} at outlet {outlet!r}. Fabric assignments: {rows}"
            )
        if self.owp_area_km2 is not None and not np.isclose(
            sum(network.area_km2), self.owp_area_km2, rtol=1e-6, atol=1e-6
        ):
            raise ValueError(
                f"CAMELS OWP area mismatch for {self.gauge_id} at {outlet}. Verify the fabric vintage and reach versus nexus."
            )

    def forcing(self, count):
        frame = _hourly(self.weather, "time", *DYNAMIC_INPUTS, times=self.times)
        values = frame.to_numpy(dtype=np.float64, copy=True)
        bad = ~np.isfinite(values) | (values < 0)
        bad[:, 1] |= values[:, 1] == 0
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise ValueError(
                f"Missing or invalid {DYNAMIC_INPUTS[j]} for {self.gauge_id} at {self.times[i]} UTC"
            )
        # No duplicated files or [divide, all hours, feature] allocation.
        # Only the weather is shared. Each site retains its own LSTM state.
        return torch.from_numpy(values).expand(count, -1, -1)

    def observations(self):
        gauge = self.gauge_id
        flow = _one(self.data_dir / "hourly", f"**/{gauge}-usgs-hourly.csv")
        records = _hourly(flow, "date", "QObs(mm/h)", times=self.times)
        # The hourly product normalized the measured flow by the CAMELS
        # forcing-header area in m². The routed footprint may differ.
        header = _one(
            self.data_dir / "basin_mean_forcing" / "nldas",
            f"**/{gauge}_*_forcing_leap.txt",
        )
        with header.open() as stream:
            stream.readline()
            stream.readline()
            area_m2 = int(stream.readline())
        if area_m2 <= 0:
            raise ValueError(f"Nonpositive CAMELS reference area in {header}")
        # The basin and polygon footprints can differ. Allow two orders of
        # magnitude either way while catching m² versus km² header mistakes.
        if self.owp_area_km2 is not None and not (
            self.owp_area_km2 / 100 <= area_m2 / 1e6 <= self.owp_area_km2 * 100
        ):
            raise ValueError(
                f"Implausible CAMELS reference area {area_m2} m² in {header}. Check units against {self.owp_area_km2} km²."
            )
        # The lumped CAMELS reader masks negative USGS sentinel values.
        obs = records["QObs(mm/h)"]
        depths = obs.where(obs >= 0).to_numpy(dtype=np.float64)
        q = depths * (area_m2 / 3_600_000)
        if np.isinf(q).any():
            raise ValueError(f"Nonfinite hourly discharge at {gauge}")
        metadata = {
            "gauge_id": gauge,
            "config": str(self.config),
            "forcing_file": str(self.weather),
            "observation_file": str(flow),
            "area_file": str(header),
            "normalization_area_m2": area_m2,
            "forcing_scope": "basin mean shared across divides",
            "clock": "original hourly UTC labels",
        }
        return torch.from_numpy(q).unsqueeze(0), metadata
