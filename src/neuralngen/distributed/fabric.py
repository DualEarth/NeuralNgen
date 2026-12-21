"""Read NextGen reach networks without loading geometry or changing the source.

Routing uses the local catchment area, the reach hydraulic attributes and the
connectivity flowpath -> nexus -> flowpath. A reach cut exports one terminal
discharge. A nexus cut includes all reaches discharging into that nexus.
"""

from __future__ import annotations

import heapq
import math
import sqlite3
import warnings
from contextlib import closing, contextmanager
from dataclasses import dataclass, fields
from numbers import Integral, Real
from pathlib import Path
from typing import NamedTuple


def _valid_id(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def _validated_ids(divide_ids):
    ids = tuple(divide_ids)
    if (
        isinstance(divide_ids, str)
        or not ids
        or not all(map(_valid_id, ids))
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique nonempty string divide_ids")
    return ids


def _positive(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class CompoundSection:
    """Channel bankfull depth, bankfull width, total overbank width and Manning n.

    All dimensions are in metres. Width includes both banks. The overbank
    width includes the main channel. Each tuple follows Network.reach_ids.
    """

    bankfull_depth_m: tuple[float, ...]
    top_width_m: tuple[float, ...]
    floodplain_width_m: tuple[float, ...]
    floodplain_n: tuple[float, ...]

    def __post_init__(self):
        count = None
        for field in fields(self):
            try:
                values = tuple(getattr(self, field.name))
            except TypeError as exc:
                raise ValueError(f"Expected one {field.name} per reach") from exc
            if count is None:
                count = len(values)
            if not values or len(values) != count:
                raise ValueError(f"Expected one {field.name} per reach")
            for i, value in enumerate(values):
                if not _positive(value):
                    raise ValueError(
                        f"Expected finite positive {field.name} at reach index {i}"
                    )
            object.__setattr__(self, field.name, values)
        for i, (top, flood) in enumerate(
            zip(self.top_width_m, self.floodplain_width_m)
        ):
            if flood < top:
                raise ValueError(
                    f"Expected floodplain_width_m >= top_width_m at reach index {i}"
                )


@dataclass(frozen=True)
class Network:
    """One divide per reach, in upstream-to-downstream order, with one outlet.

    downstream[i] is a row index, or -1 at any face entering the common
    outlet nexus. Each terminal reach retains its own discharge and area.
    Width is bed width. Slope is hydraulic bed slope in m/m.
    Manning n is in s/m^(1/3).
    """

    divide_ids: tuple[str, ...]
    downstream: tuple[int, ...]
    area_km2: tuple[float, ...]
    length_m: tuple[float, ...]
    width_m: tuple[float, ...]
    slope: tuple[float, ...]
    manning_n: tuple[float, ...]
    reach_ids: tuple[str, ...]
    nexus_ids: tuple[str, ...]
    section: CompoundSection | None = None

    def __post_init__(self):
        for field in fields(self):
            if field.name == "section":
                continue
            value = getattr(self, field.name)
            if (
                isinstance(value, str)
                or len(value) == 0
                or len(value) != len(self.divide_ids)
            ):
                raise ValueError(
                    f"Expected one {field.name} value per reach in a nonempty network"
                )
            object.__setattr__(self, field.name, tuple(value))
        for ids in (self.divide_ids, self.reach_ids, self.nexus_ids):
            if not all(map(_valid_id, ids)):
                raise ValueError(
                    "Expected nonempty string IDs without surrounding whitespace"
                )
        for ids in (self.divide_ids, self.reach_ids):
            if len(ids) != len(set(ids)):
                raise ValueError("Expected unique reach and divide IDs")
        if set(self.reach_ids).intersection(self.nexus_ids):
            raise ValueError("Ambiguous reach and nexus IDs")
        outlets = {
            nx for nx, target in zip(self.nexus_ids, self.downstream) if target == -1
        }
        if len(outlets) != 1:
            raise ValueError(
                "Expected one connected network with a single outlet nexus"
            )
        links = {}
        for i, (target, nx) in enumerate(zip(self.downstream, self.nexus_ids)):
            if (
                isinstance(target, bool)
                or not isinstance(target, Integral)
                or not (target == -1 or i < target < len(self))
            ):
                raise ValueError(
                    f"Invalid downstream index at {self.reach_ids[i]} (expected forward order)"
                )
            if links.setdefault(nx, target) != target:
                raise ValueError(f"Nexus {nx} has conflicting downstream reaches")
        for name in ("area_km2", "length_m", "width_m", "slope", "manning_n"):
            for reach, value in zip(self.reach_ids, getattr(self, name)):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not math.isfinite(value)
                    or value < 0
                    or (name != "slope" and value == 0)
                ):
                    rule = "nonnegative" if name == "slope" else "positive"
                    raise ValueError(
                        f"Expected finite {rule} {name} for {reach}, got {value!r}"
                    )

        if self.section is not None:
            if not isinstance(self.section, CompoundSection) or len(
                self.section.top_width_m
            ) != len(self):
                raise ValueError("Expected a CompoundSection with one row per reach")
            for r, bottom, top in zip(
                self.reach_ids, self.width_m, self.section.top_width_m
            ):
                if top <= bottom:
                    raise ValueError(f"Expected top_width_m > bed width for {r}")

    def __len__(self):
        return len(self.divide_ids)

    @property
    def upstream_area_km2(self) -> tuple[float, ...]:
        """Cumulative drainage area including each reach's own divide."""
        areas = list(self.area_km2)
        for i, d in enumerate(self.downstream):
            if d != -1:
                areas[d] += areas[i]
        return tuple(areas)


@contextmanager
def _reader(path):
    # Only connection-local temp tables are created. Read within one snapshot.
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        yield db


def _request(db, ids):
    db.execute("CREATE TEMP TABLE requested(id TEXT PRIMARY KEY)")
    db.executemany("INSERT INTO temp.requested VALUES (?)", ((k,) for k in ids))


def _columns(db, table):
    columns = {
        row[1].lower()
        for row in db.execute("SELECT * FROM pragma_table_info(?)", (table,))
    }
    if not columns:
        raise ValueError(f"Missing GeoPackage table {table}")
    return columns


def _indexed(rows, label, *, allow_identical=False):
    indexed = {}
    for key, *values in rows:
        if not _valid_id(key):
            raise ValueError(f"Invalid {label} ID {key!r}")
        if key in indexed and not (allow_identical and indexed[key] == values):
            raise ValueError(f"Duplicate or conflicting {label} for {key}")
        indexed[key] = values
    return indexed


def _ordered(downstream):
    """Deterministic Kahn sort. No recursion depth limit on long rivers."""
    indegree = dict.fromkeys(downstream, 0)
    for target in downstream.values():
        if target is not None:
            indegree[target] += 1
    ready = [r for r, d in indegree.items() if d == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        r = heapq.heappop(ready)
        order.append(r)
        target = downstream[r]
        if target is not None:
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, target)
    if len(order) != len(downstream):
        raise ValueError("Cycle in flowpath network")
    return tuple(order)


class _Channel(NamedTuple):
    """Hydraulic columns selected in the order used by the SQL projection."""

    length_m: float
    width_m: float
    slope: float
    manning_n: float
    waterbody: object
    nexus: str | None
    depth: float | None = None
    top: float | None = None
    floodplain: float | None = None
    floodplain_n: float | None = None
    side: float | None = None


def _section_columns(columns):
    # Older datasets omit Y, and ChSlp alone has incompatible conventions.
    if "y" not in columns:
        return ""
    required = ("Y", "TopWdth", "TopWdthCC", "nCC")
    for name in required:
        if name.lower() not in columns:
            raise ValueError(f"Missing {name} for compound channel with Y")
    return "," + ",".join(required) + (",ChSlp" if "chslp" in columns else "")


def _check_bank_slope(network, attributes):
    # Validate the redundant source field against the supplied geometry.
    # Some producers report run/rise, others rise/run. The solver uses
    # widths and depth directly and never inverts an assumed convention.
    section = network.section
    for i, r in enumerate(network.reach_ids):
        raw = attributes[r].side
        span = section.top_width_m[i] - network.width_m[i]
        twice_depth = 2 * section.bankfull_depth_m[i]
        if not _positive(raw) or not any(
            math.isclose(span, predicted, rel_tol=1e-5, abs_tol=1e-6)
            for predicted in (twice_depth * raw, twice_depth / raw)
        ):
            raise ValueError(f"Inconsistent ChSlp, widths and bankfull depth for {r}")


def _load(db, outlet):
    # Match ngen's v2.2 and v4 naming. Read topology from flowpaths even
    # for v4 beta, where divides does not have a flowpath_toid column.
    v4 = "nexus_id" in _columns(db, "nexus")
    nx, dest = ("nexus_id", "nexus_toid") if v4 else ("id", "toid")
    reach, downstream = ("flowpath_id", "flowpath_toid") if v4 else ("id", "toid")
    flow_cols = _columns(db, "flowpaths")
    lake = "lake_id" if "lake_id" in flow_cols else "NULL"
    transfer = "ibt" if "ibt" in flow_cols else "NULL"
    local_area = "areasqkm" if "areasqkm" in flow_cols else "NULL"
    total = "total_dasqkm" if v4 else "tot_drainage_areasqkm"
    if total not in flow_cols:
        total = "NULL"
    tables = {
        r[0].lower()
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
        )
    }
    table = (
        "flowpath-attributes"
        if "flowpath-attributes" in tables
        else "flowpath_attributes"
    )
    cols = _columns(db, table)
    length = "length_m" if "length_m" in cols else "lengthm"
    # A subset may retain the receiving lake nexus but lose the primary ID.
    lake_columns = [
        name
        for name in ("waterbodyid", "rl_nhdwaterbodycomid", "waterbody_nex_id")
        if name in cols
    ]
    waterbody = f"COALESCE({','.join(lake_columns)}, NULL)" if lake_columns else "NULL"
    attr_nexus = downstream if downstream in cols else "NULL"
    section_columns = _section_columns(cols)

    # UNION (rather than UNION ALL) terminates on cycles. Connectivity
    # validation below rejects them. Only IDs are indexed, never geometries.
    where = ""
    params = ()
    by_nexus = False
    if outlet is not None:
        if not _valid_id(outlet):
            raise ValueError("The outlet must be a flowpath or nexus ID")
        # An external receiver such as wb-0 can appear at every terminal
        # nexus. Reject it before asking SQL for its upstream closure.
        by_reach, by_nexus = db.execute(
            f"""
            SELECT EXISTS(SELECT 1 FROM flowpaths WHERE {reach}=?),
                   EXISTS(SELECT 1 FROM nexus WHERE {nx}=?)
        """,
            (outlet, outlet),
        ).fetchone()
        if by_reach and by_nexus:
            raise ValueError(
                f"Ambiguous outlet {outlet} matches both a reach and a nexus"
            )
        if not by_reach and not by_nexus:
            raise ValueError(
                f"Unknown outlet {outlet}. Expected a flowpath or nexus ID"
            )
        # At a nexus include every incoming branch, excluding its receiver.
        seed = (
            f"SELECT {reach} FROM flowpaths WHERE {downstream}=?"
            if by_nexus
            else "VALUES (?)"
        )
        where = f"""WHERE {reach} IN (
            WITH RECURSIVE upstream(id) AS (
                {seed}
                UNION
                SELECT f.{reach} FROM upstream u JOIN nexus n ON n.{dest}=u.id
                JOIN flowpaths f ON f.{downstream}=n.{nx}
            ) SELECT id FROM upstream
        )"""
        params = (outlet,)
    db.execute(
        f"""CREATE TEMP TABLE selected AS
        SELECT {reach} AS reach_id, divide_id, {downstream} AS nexus_id, {lake} AS lake, {transfer} AS transfer, {local_area} AS local_area, {total} AS drainage
        FROM flowpaths {where}""",
        params,
    )
    if outlet is None:
        # Stop before building Python objects for an entire multi-basin fabric.
        terminals = db.execute(f"""SELECT DISTINCT s.nexus_id
            FROM temp.selected s JOIN nexus n ON s.nexus_id=n.{nx}
            WHERE n.{dest} IS NULL OR n.{dest} NOT IN (SELECT reach_id FROM temp.selected)
            LIMIT 2""").fetchall()
        if len(terminals) > 1:
            raise ValueError(
                "Expected a single outlet. Supply a flowpath or nexus ID to select one upstream basin"
            )
    reaches = _indexed(db.execute("SELECT * FROM temp.selected"), "flowpath")
    if not reaches:
        if by_nexus:
            raise ValueError(f"No incoming flowpaths at outlet nexus {outlet}")
        raise ValueError("No flowpaths")
    nexus = _indexed(
        db.execute(f"""SELECT {nx},{dest} FROM nexus
        WHERE {nx} IN (SELECT nexus_id FROM temp.selected)"""),
        "nexus",
        allow_identical=True,
    )
    rows = _indexed(
        db.execute(f"""SELECT {reach},{length},BtmWdth,So,n,{waterbody},{attr_nexus}{section_columns}
        FROM "{table}" WHERE {reach} IN (SELECT reach_id FROM temp.selected)"""),
        "channel attributes",
        allow_identical=True,
    )
    attributes = {r: _Channel(*values) for r, values in rows.items()}
    divide_cols = _columns(db, "divides")
    linkage = downstream if downstream in divide_cols else "NULL"
    reference = reach if reach in divide_cols else "NULL"
    divide_where = ""
    divide_params = ()
    if outlet:
        divide_where = "WHERE divide_id IN (SELECT divide_id FROM temp.selected)"
        if linkage != "NULL":
            # Also walk divide -> nexus -> selected reach. A missing tributary
            # flowpath must not silently delete its divide from an outlet cut.
            divide_where += f""" OR {linkage} IN (
                SELECT {nx} FROM nexus WHERE {dest} IN (SELECT reach_id FROM temp.selected)
            )"""
            if by_nexus:
                # Only a nexus cut includes all siblings at the outlet.
                divide_where += f" OR {linkage}=?"
                divide_params = (outlet,)
    divides = _indexed(
        db.execute(
            f"SELECT divide_id,areasqkm,{linkage},{reference} FROM divides {divide_where}",
            divide_params,
        ),
        "divide",
    )
    links = {}
    for r, (divide, nx_id, lake_id, ibt, _, _) in reaches.items():
        if divide not in divides:
            raise ValueError(f"Missing divide {divide} for reach {r}")
        if nx_id not in nexus:
            raise ValueError(f"Missing nexus {nx_id} for reach {r}")
        if linkage != "NULL" and divides[divide][1] != nx_id:
            raise ValueError(
                f"Divide {divide} and flowpath {r} disagree on the downstream nexus"
            )
        ref = divides[divide][2]
        if reference != "NULL" and ref != r and (v4 or str(ref).startswith("wb-")):
            raise ValueError(f"Divide {divide} refers to a different flowpath from {r}")
        if ibt:
            raise ValueError(f"Interbasin transfer is unsupported for {r}")
        if r not in attributes:
            raise ValueError(f"Missing channel attributes for {r}")
        if attr_nexus != "NULL" and attributes[r].nexus != nx_id:
            raise ValueError(
                f"Channel attributes and flowpath {r} disagree on the downstream nexus"
            )
        if lake_id is not None or attributes[r].waterbody is not None:
            raise ValueError(f"Lake routing is unsupported for {r}")
        target = nexus[nx_id][0]
        if target is not None and not _valid_id(target):
            raise ValueError(f"Invalid downstream ID at {nx_id}")
        # NGIAB subsets may retain a downstream nexus whose receiver lies
        # outside the subset. Such a cut is valid only at a unique outlet.
        links[r] = target if target in reaches else None
    unrouted = divides.keys() - {v[0] for v in reaches.values()}
    if unrouted:
        raise ValueError(f"Unrouted divides in subset including {min(unrouted)}")
    order = _ordered(links)
    terminals = [r for r in order if links[r] is None]
    if outlet is not None:
        selected = {reaches[r][1] if by_nexus else r for r in terminals}
        if selected != {outlet}:
            raise ValueError(f"Invalid upstream closure for {outlet}")
    indices = {r: i for i, r in enumerate(order)}
    section = None
    if section_columns:
        section = CompoundSection(
            bankfull_depth_m=tuple(attributes[r].depth for r in order),
            top_width_m=tuple(attributes[r].top for r in order),
            floodplain_width_m=tuple(attributes[r].floodplain for r in order),
            floodplain_n=tuple(attributes[r].floodplain_n for r in order),
        )
    network = Network(
        divide_ids=tuple(reaches[r][0] for r in order),
        downstream=tuple(indices.get(links[r], -1) for r in order),
        area_km2=tuple(divides[reaches[r][0]][0] for r in order),
        length_m=tuple(attributes[r].length_m for r in order),
        width_m=tuple(attributes[r].width_m for r in order),
        slope=tuple(attributes[r].slope for r in order),
        manning_n=tuple(attributes[r].manning_n for r in order),
        reach_ids=order,
        nexus_ids=tuple(reaches[r][1] for r in order),
        section=section,
    )
    if section and "chslp" in cols:
        _check_bank_slope(network, attributes)
    # Paired area discrepancies can cancel at a confluence. Always use
    # the local polygon area that defines the weather and runoff footprint.
    discrepancies = []
    for r, area in zip(order, network.area_km2):
        reported = reaches[r][-2]
        if reported is not None and (
            not _positive(reported) or abs(area - reported) > area * 1e-6
        ):
            discrepancies.append((r, area, reported))
    if discrepancies:
        r, area, reported = discrepancies[0]
        warnings.warn(
            f"Local area differs on {len(discrepancies)} selected flowpath(s), "
            f"including {r}. Using divide area {area:.6g} km² there. "
            f"Flowpath areasqkm is {reported!r}. Check the source polygons before training.",
            stacklevel=3,
        )
    # Stored totals can differ from the topological area at a cut. Do not
    # silently add the discrepancy as lateral runoff or rescale the observations.
    for terminal in terminals:
        reported = reaches[terminal][-1]
        if reported is not None and (
            not isinstance(reported, Real)
            or not math.isfinite(reported)
            or reported <= 0
        ):
            raise ValueError(f"Invalid stored drainage area at {terminal}")
        # A flowpath total can already include some or all of its siblings.
        # Neither individual totals nor their sum reliably represent a nexus.
        if len(terminals) > 1 or reported is None:
            continue
        computed = network.upstream_area_km2[-1]
        if not math.isclose(computed, reported, rel_tol=1e-6):
            warnings.warn(
                f"Outlet {terminal} drains {computed:.6g} km² in this subset, "
                f"but the fabric reports {reported:.6g} km². Check for missing tributaries "
                "or a gauge located at a downstream junction before training.",
                stacklevel=3,
            )
    return network


def load_network(path: str | Path, *, outlet: str | None = None) -> Network:
    """Read one upstream basin from a NextGen GeoPackage.

    Specify an exact flowpath ID to select its own upstream closure, or a
    nexus ID to include all incoming branches. A complete single-outlet subset
    needs no outlet argument. Requires nonnegative bed slopes, positive
    dimensions and n, and no lakes. Files with bankfull depth Y also require
    complete compound widths and overbank roughness. Without Y the loaded
    section is rectangular.
    """
    try:
        with _reader(path) as db:
            return _load(db, outlet)
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Cannot read NextGen reach network in {path}: {exc}") from exc


def write_example_gpkg(path: str | Path) -> Path:
    """Write the relational portion of a synthetic three-reach v2.2 fixture.

    For training tests only. This omits GIS geometries. Refuses to overwrite.
    """
    path = Path(path)
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
        CREATE TABLE divides(divide_id TEXT PRIMARY KEY, toid TEXT, areasqkm REAL);
        CREATE TABLE flowpaths(id TEXT PRIMARY KEY, toid TEXT, divide_id TEXT);
        CREATE TABLE nexus(id TEXT, toid TEXT);
        CREATE TABLE "flowpath-attributes"(id TEXT, Length_m REAL, BtmWdth REAL, So REAL, n REAL, WaterbodyID TEXT);
        CREATE TABLE "divide-attributes"(divide_id TEXT, elev_mean REAL, slope_mean REAL);
        INSERT INTO divides VALUES ('cat-3','tnx-0',15),('cat-1','nex-3',10),('cat-2','nex-3',20);
        INSERT INTO flowpaths VALUES ('wb-3','tnx-0','cat-3'),('wb-2','nex-3','cat-2'),('wb-1','nex-3','cat-1');
        INSERT INTO nexus VALUES ('tnx-0','wb-0'),('nex-3','wb-3');
        INSERT INTO "flowpath-attributes" VALUES
            ('wb-1',3000,4,0.002,0.035,NULL),
            ('wb-2',4000,6,0.0015,0.035,NULL),
            ('wb-3',5000,9,0.001,0.035,NULL);
        INSERT INTO "divide-attributes" VALUES ('cat-2',320,17),('cat-3',215,7),('cat-1',510,25);
        """)
    return path
