"""Inspect an independently measured interior Horse Creek branch after fitting.

Only the originally fitted downstream station is eligible for model selection.
The internal station shares its weather regime and part of its streamflow, so
this is a check on spatial allocation inside a basin, not independent transfer.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diagnose import HERE, PERIODS, score
from replay import CHECKS, OUT, PLAN, log, model_for, save

from neuralngen.distributed import training as tr
from neuralngen.distributed.camels import CamelsHourly, match_branches
from neuralngen.distributed.data import _gauges, load_study
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.routing import SaintVenant, route_cuda_group

DOWN = "02297310"
UP = "02297155"
FOLDER = OUT / "nested"
# The first case is the original model. Each control changes exactly one thing.
MODES = ["distributed", "uniform_depth", "upstream_weather"]


def source():
    manifest = json.loads(PLAN.read_text())
    assert DOWN in manifest["train"] and DOWN not in manifest["holdout"]
    assert UP not in manifest["train"] and UP not in manifest["holdout"]
    path = Path(manifest["train"][DOWN])
    s = load_study(path)
    case = json.loads(path.read_text())
    case["camels_hourly"].update(gauge_id=UP, stop="2012-10-01")
    head = CamelsHourly.from_case(case, path.parent)
    assert head.times.equals(s.domain.times[: s.validation.stop])
    fabric = path.parent / case["fabric"]
    with closing(sqlite3.connect(f"file:{fabric}?mode=ro", uri=True)) as db:
        ((tagged, nexus),) = db.execute(
            'SELECT id,gage_nex_id FROM "flowpath-attributes" WHERE gage=?', (UP,)
        ).fetchall()
    net = s.domain.network
    area = {
        r: a
        for r, n, a in zip(net.reach_ids, net.nexus_ids, net.upstream_area_km2)
        if n == nexus
    }
    (face,) = match_branches(area, head.owp_area_km2)
    assert face == tagged
    (gauge,) = _gauges(net, {face}, None)
    obs, archive = head.observations()
    boundary = s.validation.stop
    masked = s.observed.new_full((2, len(s.domain.times)), torch.nan)
    masked[:, :boundary] = torch.cat([obs, s.observed[:, :boundary]])
    nested = replace(
        s,
        gauges=(gauge, s.gauges[0]),
        observed=masked,
    )
    weights = upstream_weights([nested])
    data = {
        "upstream_gauge": UP,
        "outlet": DOWN,
        "upstream_face": face,
        "confluence": nexus,
        "incident_area_km2": area,
        "upstream_area_km2": head.owp_area_km2,
        "normalization_area_m2": archive["normalization_area_m2"],
        "interior_divides": int((weights[0] > 0).sum()),
        "divides": len(net),
    }
    return s, nested, weights, head, data


@torch.no_grad()
def local():
    s, _, weights, head, data = source()
    mask = weights[0] > 0
    x = head.forcing(int(mask.sum()))
    tr._write_json(HERE / "nested.json", data)
    log("source", data)
    for e in CHECKS:
        m = model_for(e).requires_grad_(True)
        with np.load(OUT / f"e{e}/{DOWN}_reference.npz") as d:
            assert d["digest"] == m.digest().hex()
            assert d["signature"] == tr._fingerprint(s)
            original = torch.from_numpy(d["local"]).double()
        uniform = (weights[1:] @ original).expand_as(original)
        assert torch.allclose(uniform[0], weights[1] @ original)
        change = original.clone()
        state = None
        for a, b in ((0, s.train.stop), (s.validation.start, s.validation.stop)):
            for cut in tr._chunks(a, b):
                q, state = m(x[:, cut], s.domain.attributes[mask], state)
                change[mask, cut] = q.double()
        for mode, depth in zip(MODES, (original, uniform, change)):
            save(
                FOLDER / f"{e}_{mode}.npz",
                depth=depth.numpy(),
                digest=m.digest().hex(),
                signature=tr._fingerprint(s),
            )
    log("local predictions ready")


@torch.no_grad()
def route():
    s, nested, _, _, _ = source()
    net = s.domain.network
    ids = [(epoch, mode) for epoch in CHECKS for mode in MODES]
    area = torch.tensor(net.area_km2, dtype=torch.double)
    chs = []
    rates = []
    stop = s.validation.stop
    flow = torch.empty((len(ids), 2, stop), dtype=torch.double)
    for e, mode in ids:
        ch = SaintVenant(net)
        ch.prepare_cuda(torch.device("cuda:0"))
        chs.append(ch)
        with np.load(FOLDER / f"{e}_{mode}.npz") as d:
            assert d["digest"] == model_for(e).digest().hex()
            assert d["signature"] == tr._fingerprint(s)
            rates.append(torch.from_numpy(d["depth"]) * (area[:, None] / 3.6))
    states = [None] * len(ids)
    for cut in tr._chunks(0, stop):
        results = route_cuda_group(chs, [x[:, cut] for x in rates], states)
        for i, r in enumerate(results):
            flow[i, :, cut] = nested.gauge_discharge(r.discharge)
            states[i] = r.state
        if cut.stop % 6720 == 0:
            log("nested", cut.stop)
    np.save(FOLDER / "channel.npy", flow.numpy())


def evaluate(partial=False):
    s, nested, weights, _, _ = source()
    ids = [(e, m) for e in CHECKS for m in MODES]
    rows = []
    full = FOLDER / "channel.npy"
    if full.exists():
        flow = np.load(full)
        assert flow.shape == (len(ids), 2, s.validation.stop)
    elif not partial:
        raise FileNotFoundError(full)
    for i, (e, mode) in enumerate(ids):
        with np.load(FOLDER / f"{e}_{mode}.npz") as d:
            direct = (
                (weights.numpy() @ d["depth"])
                * nested._gauge_areas().numpy()[:, None]
                / 3.6
            )
        calc = {"direct": direct}
        if full.exists():
            calc["routed"] = flow[i]
            if mode == "distributed":
                path = OUT / f"e{e}/{DOWN}.npz"
                if path.is_file() or not partial:
                    with np.load(path) as r:
                        np.testing.assert_allclose(
                            r["q"], flow[i, 1], rtol=1e-10, atol=1e-10
                        )
        for kind, q in calc.items():
            for role, slc in PERIODS.items():
                for j, g in enumerate((UP, DOWN)):
                    y = nested.observed[j, slc].numpy()
                    record = score(y, q[j, slc])
                    rows.append(
                        {
                            "gauge": g,
                            "pass_count": CHECKS[e],
                            "case": mode,
                            "mode": kind,
                            "period": role,
                            **record,
                        }
                    )
    d = pd.DataFrame(rows)
    d.to_csv(
        (OUT if partial else HERE) / "nested.csv", index=False, float_format="%.10g"
    )
    print(
        d[(d.gauge == UP) & (d["mode"] == ("routed" if full.exists() else "direct"))][
            ["period", "pass_count", "case", "valid", "nse", "bias_pct", "lag_h"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("local", "route", "compare"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "local":
        local()
    elif args.action == "route":
        route()
    else:
        evaluate(args.partial)
