"""Map one static attribute record per local divide to the OWP input units."""

from __future__ import annotations

import csv
import math
import sqlite3
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .fabric import Network, _columns, _reader, _request, _valid_id, _validated_ids
from .owp import STATIC_ATTRIBUTES

# Reproduce the transformations in NGIAB_data_preprocess/create_configs.py
# for its v2.2 source. These units must not be inferred for other products.
NGIAB_V22 = {
    "elev_mean": {"column": "mean.elevation", "factor": 0.01},
    "slope_mean": {"column": "mean.slope", "degrees": True, "factor": 10.0},
}


def _specifications(mapping):
    if mapping is None:
        mapping = {name: name for name in STATIC_ATTRIBUTES}
    if not isinstance(mapping, Mapping) or set(mapping) != set(STATIC_ATTRIBUTES):
        raise ValueError(f"Map exactly these attributes: {STATIC_ATTRIBUTES}")
    specs = {}
    for name in STATIC_ATTRIBUTES:
        spec = mapping[name]
        if isinstance(spec, str):
            spec = {"column": spec}
        if not isinstance(spec, Mapping) or set(spec) - {"column", "factor", "degrees"}:
            raise ValueError(f"Invalid mapping for {name}")
        column = spec.get("column")
        degrees = spec.get("degrees", False)
        factor = spec.get("factor", 1000.0 if degrees else 1.0)
        if not _valid_id(column) or column.lower() == "divide_id":
            raise ValueError(f"Invalid source column for {name}")
        if not isinstance(degrees, bool) or (degrees and name != "slope_mean"):
            raise ValueError("Only slope_mean supports degrees")
        if (
            isinstance(factor, bool)
            or not isinstance(factor, Real)
            or not math.isfinite(factor)
            or factor <= 0
        ):
            raise ValueError(f"Invalid conversion factor for {name}")
        specs[name] = (column, degrees, factor)
    if len({v[0].lower() for v in specs.values()}) != len(specs):
        raise ValueError("Each attribute needs a distinct source column")
    return specs


def _csv_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if len(set(header)) != len(header):
            raise ValueError("Duplicate CSV column names")
        if not set(columns) <= set(header):
            raise ValueError(
                f"Missing attribute columns: {sorted(set(columns) - set(header))}"
            )
        indices = [header.index(c) for c in columns]
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Malformed attributes at CSV line {rows.line_num}")
            yield [row[i] for i in indices]


def check_divides(path: str | Path, network: Network) -> None:
    """Reject recycled IDs across fabric versions before joining attributes.

    Tables lacking a divides layer (including standalone CSV exports) cannot
    attest their source geometry. Those exports require a verified crosswalk.
    """
    if Path(path).suffix.lower() != ".gpkg":
        return
    with _reader(path) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name='divides' COLLATE NOCASE"
        ).fetchone():
            return
        _request(db, network.divide_ids)
        columns = _columns(db, "divides")
        join = ""
        if "flowpath_toid" in columns:
            toid = "d.flowpath_toid"
        elif "toid" in columns:
            toid = "d.toid"
        elif "flowpath_id" in columns:
            # ngen v4 beta stores divide-to-nexus links indirectly.
            toid = "f.flowpath_toid"
            join = "LEFT JOIN flowpaths f ON d.flowpath_id=f.flowpath_id"
        else:
            raise ValueError(f"No downstream nexus references in {path}")
        reach = "NULL"
        if "flowpath_id" in columns:
            reach = "d.flowpath_id"
        elif "id" in columns:
            reach = "d.id"
        expected = {
            key: (area, nx, r)
            for key, area, nx, r in zip(
                network.divide_ids,
                network.area_km2,
                network.nexus_ids,
                network.reach_ids,
            )
        }
        rows = db.execute(f"""SELECT d.divide_id,d.areasqkm,{toid},{reach} FROM divides d {join}
                WHERE d.divide_id IN (SELECT id FROM temp.requested)""")
        for key, area, nx, ref in rows:
            if key not in expected:
                raise ValueError(f"Repeated divide {key} in {path}")
            source_area, source_nx, source_reach = expected.pop(key)
            if (
                not isinstance(area, Real)
                or not math.isclose(area, source_area, rel_tol=1e-6)
                or nx != source_nx
                # Legacy divides.id may itself be a catchment ID.
                or (
                    ref != source_reach
                    and ("flowpath_id" in columns or str(ref).startswith("wb-"))
                )
            ):
                raise ValueError(
                    f"Fabric mismatch for {key} in {path}: expected {source_area} km² via {source_reach} "
                    f"to {source_nx}, got {area} km² via {ref} to {nx}"
                )
        if expected:
            raise ValueError(f"Missing divide {min(expected)} in {path}")


def _gpkg_rows(path, columns, ids):
    with _reader(path) as db:
        table = "divide-attributes"
        available = _columns(db, table)
        for column in columns:
            if column.lower() not in available:
                raise ValueError(f"Missing {column} in {table}")
        projection = ", ".join(
            '"' + column.replace('"', '""') + '"' for column in columns
        )
        _request(db, ids)
        yield from db.execute(
            f'SELECT {projection} FROM "{table}" WHERE divide_id IN (SELECT id FROM temp.requested)'
        )


def load_attributes(
    path: str | Path, divide_ids: Sequence[str], mapping: Mapping | None = None
) -> pd.DataFrame:
    """Read CSV or GeoPackage divide-attributes using exact divide_id joins.

    Expected default columns are divide_id, elev_mean [m], slope_mean [m/km].
    Supply a canonical-name -> source-column mapping for a different provider.
    A mapping value may be a dict with column and a positive unit factor.
    For local slope angles in degrees specify degrees=True to compute
    tan(radians(angle)) * factor, with a default factor of 1000.
    """
    specs = _specifications(mapping)
    path = Path(path)
    columns = ["divide_id", *(v[0] for v in specs.values())]
    ids = _validated_ids(divide_ids)
    wanted = set(ids)
    if path.suffix.lower() == ".gpkg":
        rows = _gpkg_rows(path, columns, ids)
    elif path.suffix.lower() == ".csv":
        rows = _csv_rows(path, columns)
    else:
        raise ValueError("Expected CSV or GeoPackage static attributes")
    data = {}
    try:
        for key, *values in rows:
            if key not in wanted:
                continue
            if key in data:
                raise ValueError(f"Duplicate static attributes for {key}")
            data[key] = values
    except (sqlite3.DatabaseError, csv.Error) as exc:
        raise ValueError(f"Failed to read {path}: {exc}") from exc
    finally:
        rows.close()
    missing = wanted - data.keys()
    if missing:
        raise ValueError(
            f"Missing attributes for {len(missing)} divides including {min(missing)}"
        )

    frame = pd.DataFrame(
        [data[k] for k in ids],
        columns=STATIC_ATTRIBUTES,
        index=pd.Index(ids, name="divide_id"),
    )
    for name, (_, degrees, factor) in specs.items():
        x = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x)
        if name == "slope_mean":
            valid &= x >= 0
        if degrees:
            valid &= x < 90
        if not valid.all():
            raise ValueError(f"Invalid {name} for {ids[np.flatnonzero(~valid)[0]]}")
        if degrees:
            x = np.tan(np.deg2rad(x))
        with np.errstate(over="ignore"):
            x = x * factor
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite converted {name}")
        frame[name] = x
    return frame
