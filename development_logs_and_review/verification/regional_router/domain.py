"""Check outlet footprints and recover the next receiving reach where available."""

import csv
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from events import HERE, OUT, sources

FABRIC = Path("/data/ngen/hydrofabric/conus_nextgen.gpkg")
CAMELS = Path("/data/CAMELS_US/camels_attributes_v2.0")


def attribute_areas(gauges, file, label):
    with (CAMELS / file).open() as fh:
        return {
            r["gauge_id"]: float(r[label])
            for r in csv.DictReader(fh, delimiter=";")
            if r["gauge_id"] in gauges
        }


def geometry(nets):
    outlets = {net.nexus_ids[net.downstream.index(-1)]: g for g, net in nets.items()}
    assert len(outlets) == len(nets)
    keys = ",".join("?" for _ in nets)
    with closing(
        sqlite3.connect(FABRIC.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        downstream = {
            outlets[row["id"]]: row["toid"]
            for row in conn.execute(
                f"SELECT id, toid FROM nexus WHERE id IN ({keys})", list(outlets)
            )
        }
        assert len(downstream) == len(nets)
        upstream = {g: {} for g in nets}
        receivers = {}
        for row in conn.execute(
            f"""SELECT id, toid, divide_id, areasqkm, tot_drainage_areasqkm
                FROM flowpaths WHERE toid IN ({keys}) OR id IN ({keys})""",
            [*outlets, *downstream.values()],
        ):
            if row["id"] in downstream.values():
                receivers[row["id"]] = dict(row)
            if row["toid"] in outlets:
                upstream[outlets[row["toid"]]][row["id"]] = dict(row)
        channels = {}
        matches = {}
        for row in conn.execute(
            f"""SELECT DISTINCT id, toid, gage, gage_nex_id, WaterbodyID, waterbody_nex_id,
                 Length_m, BtmWdth, So, n, Y, TopWdth, TopWdthCC, nCC
                 FROM "flowpath-attributes" WHERE id IN ({keys}) OR gage IN ({keys})""",
            [*downstream.values(), *nets],
        ):
            if row["id"] in downstream.values():
                assert row["id"] not in channels
                info = receivers[row["id"]]
                channels[row["id"]] = {
                    **dict(row),
                    "area": info["areasqkm"],
                    "divide": info["divide_id"],
                }
            if row["gage"] in nets:
                assert row["gage"] not in matches
                matches[row["gage"]] = dict(row)
    return upstream, downstream, channels, matches


def report(nets):
    upstream, downstream, channels, matches = geometry(nets)
    targets = attribute_areas(nets, "camels_owp.txt", "area_sqkm")
    usgs = attribute_areas(nets, "camels_topo.txt", "area_gages2")
    rows = []
    candidates = []
    for g, net in nets.items():
        incoming = set(upstream[g])
        selected = {net.reach_ids[i] for i, j in enumerate(net.downstream) if j == -1}
        marked = matches[g]
        assert selected.issubset(incoming) and marked["id"] in incoming
        outlet = net.nexus_ids[net.downstream.index(-1)]
        assert marked["gage_nex_id"] == outlet == marked["toid"]
        area = sum(net.area_km2)
        np.testing.assert_allclose(area, targets[g], rtol=1e-6, atol=1e-6)
        extra = channels.get(downstream[g])
        extend = bool(
            incoming == selected
            and extra is not None
            and extra["WaterbodyID"] is None
            and extra["waterbody_nex_id"] is None
        )
        if extend:
            candidates.append({"source": g, **extra})
        row = {
            "gauge": g,
            "tag": marked["id"],
            "nexus": outlet,
            "selected": " ".join(sorted(selected)),
            "incoming": " ".join(sorted(incoming)),
            "tag_selected": int(marked["id"] in selected),
            "complete": int(incoming == selected),
            "nominal_receiver": downstream[g],
            "extend": int(extend),
            "area_km2": area,
            "owp_km2": targets[g],
            "gages2_km2": usgs.get(g),
            "relative_to_gages2_pct": 100 * (area / usgs[g] - 1)
            if usgs.get(g)
            else None,
        }
        rows.append(row)
    for path, data in (
        (HERE / "domain.csv", rows),
        (OUT / "receivers.csv", candidates),
    ):
        with path.open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    report(sources())
