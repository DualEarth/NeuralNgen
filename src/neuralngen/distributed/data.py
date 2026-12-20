"""A single upstream closure, its hourly forcing grid, and downstream gauges."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .attributes import check_divides, load_attributes
from .fabric import Network, load_network
from .owp import DYNAMIC_INPUTS, OWPLSTM, STATIC_ATTRIBUTES

_DISCHARGES = {"discharge_m3s", "signed_discharge_m3s"}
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


def _records(path, key, variables):
    frame = pd.read_csv(path, dtype={key: str}, usecols=["time", key, *variables])
    frame["time"] = _hours(frame["time"])
    if frame.empty or frame[key].isna().any():
        raise ValueError(f"Missing {key} records in {path}")
    if frame.duplicated([key, "time"]).any():
        raise ValueError(f"Duplicate {key} and time in {path}")
    return frame.set_index([key, "time"])[list(variables)].astype(float)


def _forcing(path, ids):
    if path.suffix.lower() == ".nc":
        from .forcings import load_forcings

        index, values = load_forcings(path, ids)
    else:
        _csv_fields(path, ("time", "divide_id", *DYNAMIC_INPUTS))
        rows = _records(path, "divide_id", DYNAMIC_INPUTS)
        if set(rows.index.get_level_values(0)) != set(ids):
            raise ValueError("Forcing divide IDs must match the upstream closure")
        index = rows.index.get_level_values(1).unique().sort_values()
        values = (
            rows.reindex(pd.MultiIndex.from_product([ids, index]))
            .to_numpy()
            .reshape(len(ids), len(index), 2)
        )
    _continuous(index)
    if (
        not np.isfinite(values).all()
        or (values[..., 0] < 0).any()
        or (values[..., 1] <= 0).any()
    ):
        raise ValueError(
            "Missing or invalid forcing; expected precipitation in mm/h and temperature in K"
        )
    return index, torch.as_tensor(values, dtype=torch.double)


@dataclass(frozen=True)
class RoutingDomain:
    network: Network
    times: pd.DatetimeIndex


@dataclass(frozen=True)
class Domain(RoutingDomain):
    forcing: torch.Tensor
    attributes: torch.Tensor

    def records(self):
        return [
            {"divide_id": name, "area_sqkm": area, **dict(zip(STATIC_ATTRIBUTES, row))}
            for name, area, row in zip(
                self.network.divide_ids, self.network.area_km2, self.attributes.tolist()
            )
        ]


@dataclass(frozen=True)
class Gauge:
    """A reach outlet or the sum of incoming face discharges at a nexus."""

    location_id: str
    faces: tuple[int, ...]
    area_km2: float


def _gauges(network, names, outlet):
    # A flowpath cut at a confluence can exclude its sibling tributaries.
    # Never interpret this partial sum as a terminal nexus observation.
    locations = {name: (i,) for i, name in enumerate(network.reach_ids)}
    incoming = {}
    for i, name in enumerate(network.nexus_ids):
        incoming.setdefault(name, []).append(i)
    for name, faces in incoming.items():
        if name in locations:
            raise ValueError(f"Ambiguous reach and nexus ID {name}")
        if name in names and network.downstream[faces[0]] == -1 and outlet != name:
            raise ValueError(
                f"Select outlet {name} explicitly to gauge a terminal nexus"
            )
        locations[name] = tuple(faces)
    if names - locations.keys():
        raise ValueError(f"Unknown gauge locations {sorted(names - locations.keys())}")
    area = network.upstream_area_km2
    gauges = []
    seen = set()
    for name, faces in locations.items():
        if name in names:
            if faces in seen:
                raise ValueError(
                    f"Duplicate gauge for the same channel faces at {name}"
                )
            seen.add(faces)
            gauges.append(Gauge(name, faces, sum(area[i] for i in faces)))
    return tuple(gauges)


@dataclass(frozen=True)
class Study:
    domain: Domain
    gauges: tuple[Gauge, ...]
    observed: torch.Tensor  # [gauge,hour] m³/s
    train: slice
    validation: slice
    test: slice

    def __post_init__(self):
        # Python callers can construct or replace a Study without a manifest.
        # Preserve the same disjoint chronology and warm-up as load_study.
        times = _hours(self.domain.times)
        _continuous(times)
        if self.domain.times.tz is not None:
            object.__setattr__(self, "domain", replace(self.domain, times=times))
        periods = (self.train, self.validation, self.test)
        if (
            any(
                not isinstance(period, slice)
                or period.step not in (None, 1)
                or not isinstance(period.start, Integral)
                or not isinstance(period.stop, Integral)
                or not 0 < period.start < period.stop
                for period in periods
            )
            or self.train.stop != self.validation.start
            or self.validation.stop != self.test.start
            or self.test.stop != len(times)
        ):
            raise ValueError(
                "Expected contiguous, ordered training, validation and test periods after warm-up"
            )
        if self.observed.shape != (len(self.gauges), len(times)):
            raise ValueError("Expected observations for the gauge and hourly grid")
        if self.domain.forcing.shape != (
            len(self.domain.network),
            len(times),
            len(DYNAMIC_INPUTS),
        ):
            raise ValueError("Expected forcing for the divide and hourly grid")

    def first_downstream_gauges(self) -> tuple[str | None, ...]:
        """Name the first gauge encountered by water leaving each divide.

        A branch gauge is encountered before the combined nexus discharge.
        Downstream-to-upstream traversal partitions local contributing areas
        once, even when reach and junction gauges are nested. A divide below
        the last monitored location has no downstream gauge.
        """
        net = self.domain.network
        first = [None] * len(net)
        for gauge in self.gauges:
            for i in gauge.faces:
                if first[i] is None or len(gauge.faces) == 1:
                    first[i] = gauge.location_id
        for i in reversed(range(len(net))):
            j = net.downstream[i]
            if j != -1 and first[i] is None:
                first[i] = first[j]
        return tuple(first)

    def gauge_discharge(self, discharge):
        # Face discharges are signed interval means. Include only channels
        # entering this location, before the receiving divide adds any water.
        return torch.stack([discharge[list(g.faces)].sum(0) for g in self.gauges])

    def _gauge_areas(self):
        return torch.tensor([g.area_km2 for g in self.gauges], dtype=torch.double)

    def observed_depth(self):
        # A gauge aggregates its complete upstream area. This is not the
        # incremental area used to create channel lateral inflow.
        return self.observed * 3.6 / self._gauge_areas()[:, None]

    def _training_depths(self):
        """Validate fit support only when a model or loss is being fitted.

        A transferred model may have held-out gauges with no training labels.
        """
        observed = self.observed[:, self.train]
        rows = []
        for g, y in zip(self.gauges, observed):
            valid = y[torch.isfinite(y)]
            if valid.numel() < 2 or valid.min() == valid.max():
                raise ValueError(
                    f"Need varying training observations at {g.location_id}"
                )
            rows.append(valid * 3.6 / g.area_km2)
        return rows

    def new_model(self):
        """Fit moments using just this domain."""
        return new_regional_model((self,))

    def gauge_scales(self, pooled_std=None):
        # Normalize with the entire training record at each gauge. A small
        # floor in normalized depth units limits the influence of dry sites.
        y = self._training_depths()
        sigma = torch.stack([row.std(unbiased=False) for row in y])
        if pooled_std is None:
            pooled_std = torch.cat(y).std(unbiased=False)
        return (sigma + 0.1 * pooled_std) * self._gauge_areas() / 3.6


def _weather_moments(studies):
    """Pool site-hour statistics without concatenating all forcing archives."""
    count = 0
    for study in studies:
        x = study.domain.forcing[:, study.train]
        size = x.shape[0] * x.shape[1]
        scale, centre = torch.std_mean(x, dim=(0, 1), unbiased=False)
        if not count:
            mean, std = centre, scale
        else:
            # Within-basin variance plus between-basin variance about the
            # shared mean. Center the differences before squaring.
            part = size / (count + size)
            delta = centre - mean
            std = torch.sqrt(
                (1 - part) * std.square()
                + part * scale.square()
                + part * (1 - part) * delta.square()
            )
            mean = mean + part * delta
        count += size
    return std, mean


def new_regional_model(studies: tuple[Study, ...]) -> OWPLSTM:
    """One model and set of training moments for all contributing sites."""
    if not studies:
        raise ValueError("Supply at least one training basin")
    valid = torch.cat([row for s in studies for row in s._training_depths()])
    static = torch.cat([s.domain.attributes for s in studies])
    dynamic_std, dynamic_mean = _weather_moments(studies)
    static_std, static_mean = torch.std_mean(static, dim=0, unbiased=False)
    mean = torch.cat([dynamic_mean, static_mean])
    std = torch.cat([dynamic_std, static_std])
    constant = std == 0
    model = OWPLSTM(
        mean, std.masked_fill(constant, 1), valid.mean(), valid.std(unbiased=False)
    )
    # A constant predictor gives no evidence about its coefficient. Keeping
    # its random initial column could drive spurious transfer predictions.
    with torch.no_grad():
        model.network.lstm.weight_ih_l0[:, constant] = 0
    return model


def _manifest(path):
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf8"))
    allowed = {
        "fabric",
        "outlet",
        "attributes",
        "mapping",
        "forcings",
        "observations",
        "train_start",
        "validation_start",
        "test_start",
    }
    if not isinstance(cfg, dict) or set(cfg) - allowed:
        raise ValueError(f"Expected a case mapping with keys from {sorted(allowed)}")
    for field in ("fabric", "forcings"):
        if not cfg.get(field):
            raise ValueError(f"Missing {field} in case file")
    return cfg, path.parent


def _network(cfg, root):
    net = load_network(root / cfg["fabric"], outlet=cfg.get("outlet"))
    for i, j in enumerate(net.downstream):
        if j != -1:
            continue
        if net.slope[i] <= 0:
            raise ValueError("A free outfall requires a positive terminal bed slope")
        if net.slope[i] * net.length_m[i] <= np.spacing(1.0):
            warnings.warn(
                f"Almost flat terminal {net.reach_ids[i]}. Bed drop is below float64 "
                "resolution at one metre. Verify downstream boundary conditions "
                "before interpreting the nearly stagnant outfall.",
                stacklevel=3,
            )
    return net


def load_routing_domain(path):
    """Read topology and reference UTC clock without loading meteorology.

    The native CSV reader checks every divide against this clock. Values and
    attributes were already validated when creating the realization.
    """
    cfg, root = _manifest(path)
    net = _network(cfg, root)
    source = root / cfg["forcings"]
    first = net.divide_ids[0]
    if source.suffix.lower() == ".nc":
        from .forcings import reference_clock

        times = reference_clock(source, first)
    else:
        _csv_fields(source, ("time", "divide_id"))
        blocks = []
        with pd.read_csv(
            source,
            dtype={"divide_id": str},
            usecols=["time", "divide_id"],
            chunksize=65536,
        ) as reader:
            for frame in reader:
                keep = frame.divide_id == first
                if keep.any():
                    blocks.append(frame.loc[keep, "time"])
        if not blocks:
            raise ValueError(f"Missing reference forcing clock for {first}")
        times = _hours(pd.concat(blocks, ignore_index=True)).sort_values()
    _continuous(times)
    return RoutingDomain(net, times)


def load_domain(path):
    """Inference requires no observations, split dates or training files."""
    cfg, root = _manifest(path)
    net = _network(cfg, root)
    source = root / cfg.get("attributes", cfg["fabric"])
    if source.resolve() != (root / cfg["fabric"]).resolve():
        check_divides(source, net)
    attrs = load_attributes(source, net.divide_ids, cfg.get("mapping"))
    index, forcing = _forcing(root / cfg["forcings"], net.divide_ids)
    return Domain(
        net,
        index,
        forcing,
        torch.tensor(
            attrs.loc[:, list(STATIC_ATTRIBUTES)].to_numpy(), dtype=torch.double
        ),
    )


def load_study(path):
    cfg, root = _manifest(path)
    required = ["observations", "train_start", "validation_start", "test_start"]
    if not all(cfg.get(k) for k in required):
        raise ValueError(f"Training requires {required}")
    domain = load_domain(path)
    index = domain.times
    t, v, s = index.get_indexer(_hours([cfg[k] for k in required[1:]])).tolist()
    if not 0 < t < v < s < len(index):
        raise ValueError(
            "Supply distinct ordered UTC split starts after forcing warm-up"
        )
    source = root / cfg["observations"]
    # Negative gauge sentinel codes are common. Only treat a negative number
    # as a measured reversal when explicitly labelled as signed discharge.
    fields = _csv_fields(source, ("time", "location_id", *_DISCHARGES)) & _DISCHARGES
    if len(fields) != 1:
        raise ValueError(
            "Supply exactly one discharge_m3s or signed_discharge_m3s column"
        )
    field = fields.pop()
    rows = _records(source, "location_id", [field])
    names = set(rows.index.get_level_values(0))
    if not rows.index.get_level_values(1).isin(index).all():
        raise ValueError("Gauge records outside forcing period")
    gauges = _gauges(domain.network, names, cfg.get("outlet"))
    keys = pd.MultiIndex.from_product([[g.location_id for g in gauges], index])
    values = rows.reindex(keys).to_numpy().reshape(len(gauges), len(index))
    if np.isinf(values).any() or (field == "discharge_m3s" and (values < 0).any()):
        raise ValueError(
            "Invalid discharge; encode missing observations with blank entries"
        )
    for gauge, series in zip(gauges, values):
        if domain.network.downstream[gauge.faces[0]] == -1 and (series < 0).any():
            raise ValueError(
                f"Reverse flow at free outfall {gauge.location_id}. Extend the domain downstream"
            )
    return Study(
        domain,
        gauges,
        torch.tensor(values, dtype=torch.double),
        slice(t, v),
        slice(v, s),
        slice(s, len(index)),
    )
