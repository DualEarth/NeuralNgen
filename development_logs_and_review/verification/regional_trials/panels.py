"""Rebuild development panels from the verified source-only replay arrays."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from approximation import read
from diagnose import SCRATCH
from replay import PLAN
from verify_owp_snow_pilot import PROBES, SOURCES

from neuralngen.distributed.data import Domain, Study, _gauges, load_routing_domain
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.training import _Region

HERE = Path(__file__).resolve().parent
OUT = SCRATCH / "trials"
PANELS = {
    "pilot": (SOURCES, PROBES),
    "confirm": (
        (
            "01134500",
            "01169000",
            "02297310",
            "02349900",
            "03340800",
            "04197170",
            "04256000",
            "08066200",
            "09492400",
            "09512280",
            "11176400",
            "11468500",
        ),
        (
            "01137500",
            "01181000",
            "02296500",
            "02427250",
            "03346000",
            "04224775",
            "09510200",
            "11151300",
            "11473900",
        ),
    ),
}


def panel_case(path, g, clock):
    net = load_routing_domain(path).network
    with np.load(SCRATCH / f"e3/{g}_local.npz") as data:
        np.testing.assert_array_equal(data["divide"], net.divide_ids)
        area = float(data["area"])
        a = torch.from_numpy(data["attributes"])
        label = str(data["location"])
        sensors = _gauges(net, {label}, label)
        assert len(sensors) == 1 and np.isclose(sensors[0].area_km2, area)
        response = read(g, data["divide"])
    with np.load(SCRATCH / f"history/{g}.npz") as full:
        assert str(full["gauge"]) == g
        hours = pd.DatetimeIndex(full["time"])
        if clock == "year":
            first = hours.get_loc("2008-12-01 00:00:00")
            start = first + 744
            validate = start + 52 * 168
            stop = validate + 26 * 168
        else:
            months = {
                "short": ("2008-12-01", "2009-01-01"),
                "spin": ("2008-01-01", "2009-01-01"),
                "decade": ("2000-10-01", "2001-10-01"),
            }
            first, start = hours.get_indexer(pd.to_datetime(list(months[clock])))
            validate = hours.get_loc("2011-10-01 00:00:00")
            stop = len(hours)
        cut = slice(first, stop)
        weather = torch.from_numpy(full["weather"][cut]).double()
        observed = torch.from_numpy(full["observed"][cut]).double()
    assert 0 <= first < start < validate < stop
    # Only a masked last placeholder is needed to make an ordinary Study.
    # This function never reads a target from the formal temporal test year.
    times = hours[cut].append(
        pd.DatetimeIndex([hours[stop - 1] + pd.Timedelta(hours=1)])
    )
    x = torch.cat([weather, weather[-1:]]).expand(len(a), -1, -1)
    y = torch.cat([observed, observed.new_full((1,), torch.nan)])[None]
    region = Domain(net, times, x, a)
    study = Study(
        region,
        sensors,
        y,
        slice(start - first, validate - first),
        slice(validate - first, stop - first),
        slice(stop - first, stop - first + 1),
        {"gauge_id": g},
    )
    return study, torch.from_numpy(response)


def panel(name, clock):
    source, probe = PANELS[name]
    plan = json.loads(PLAN.read_text())
    assert not set(source) & set(probe) and not set(source + probe) & set(
        plan["holdout"]
    )
    assert set(source + probe) <= set(plan["train"])
    cases, taps = zip(*(panel_case(plan["train"][g], g, clock) for g in source + probe))
    # Check the divide, reach, nexus and station identities across both groups.
    keys = set()
    for s in cases:
        net = s.domain.network
        names = set(net.divide_ids + net.reach_ids + net.nexus_ids)
        assert not keys & names
        keys.update(names)
    fit = cases[: len(source)]
    probes = []
    for s in cases[len(source) :]:
        y = s.observed.clone()
        y[:, : s.validation.start] = torch.nan
        probes.append(replace(s, observed=y))
    return (fit, torch.cat(taps[: len(source)], 1)), (
        tuple(probes),
        torch.cat(taps[len(source) :], 1),
    )


class Arrays:
    def __init__(self, studies, kernels, device):
        self.gauges = [s.camels_source["gauge_id"] for s in studies]
        self.area = upstream_weights(studies).to(device)
        self.attributes = torch.cat([s.domain.attributes for s in studies]).to(device)
        self.index = (self.area > 0).to(torch.int64).argmax(0)
        assert torch.all((self.area > 0).sum(0) == 1)
        self.train = studies[0].train
        self.validation = studies[0].validation
        self.date = studies[0].domain.times
        self.end = self.validation.stop
        self.weather = torch.cat(
            [s.domain.forcing[:1, : self.end] for s in studies]
        ).to(device)
        self.observed = torch.cat([s.observed_depth()[:, : self.end] for s in studies])
        self.taps = kernels.to(device)
        self.studies = studies


if __name__ == "__main__":
    for name in PANELS:
        for years in ("year", "short", "decade"):
            a, b = panel(name, years)
            _Region(a[0])
            print(name, years, len(a[0]), a[1].shape, b[1].shape, a[0][0].train)
