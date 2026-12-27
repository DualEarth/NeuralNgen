"""Probe the terminal free boundary by extending complete source-basin outlets."""

import csv
import time

import numpy as np
import torch
from events import HERE, OUT, CompoundSection, Network, SaintVenant, sources, storm


def extend(net, row):
    """Join all terminal faces to the next actual hydrofabric channel."""
    section = net.section
    return Network(
        divide_ids=net.divide_ids + (row["divide"],),
        downstream=tuple(len(net) if i == -1 else i for i in net.downstream) + (-1,),
        area_km2=net.area_km2 + (float(row["area"]),),
        length_m=net.length_m + (float(row["Length_m"]),),
        width_m=net.width_m + (float(row["BtmWdth"]),),
        slope=net.slope + (float(row["So"]),),
        manning_n=net.manning_n + (float(row["n"]),),
        reach_ids=net.reach_ids + (row["id"],),
        nexus_ids=net.nexus_ids + (row["toid"],),
        section=CompoundSection(
            bankfull_depth_m=section.bankfull_depth_m + (float(row["Y"]),),
            top_width_m=section.top_width_m + (float(row["TopWdth"]),),
            floodplain_width_m=section.floodplain_width_m + (float(row["TopWdthCC"]),),
            floodplain_n=section.floodplain_n + (float(row["nCC"]),),
        ),
    )


@torch.no_grad()
def solve(net, x, faces):
    ch = SaintVenant(net)
    initial = ch(x[:, :168]).state
    result = ch(x[:, 168:], initial)
    subset = torch.zeros(len(net), dtype=torch.bool)
    subset[: len(faces)] = True
    mask = subset[ch.reach]
    q = result.discharge[: len(faces)][faces]
    source_m3 = float(x[:, 168:].sum()) * 3600

    def storage(state):
        return (ch.area(state.depth)[mask] * ch.dx[mask]).sum()

    difference = storage(result.state) - storage(initial)
    err = float(difference + q.sum() * 3600) - source_m3
    assert abs(err) < 1e-4
    return q.numpy(), err


def compare(row, net):
    g = row["source"]
    path = OUT / f"boundary_{g}.npz"
    if not path.exists():
        x, _, times = storm(g, net)
        cut = np.array(net.downstream) == -1
        clipped, err_a = solve(net, x, cut)
        x2 = torch.cat((x, torch.zeros_like(x[:1])))
        extended, err_b = solve(extend(net, row), x2, cut)
        np.savez(
            path,
            clipped=clipped,
            extended=extended,
            error=max(abs(err_a), abs(err_b)),
            local=x[:, 168:].sum(0).numpy(),
            time=times[168:],
        )
    with np.load(path) as d:
        direct = d["clipped"].sum(0)
        connected = d["extended"].sum(0)
        diff = connected - direct
        return {
            "gauge": g,
            "receiver": row["id"],
            "faces": len(d["clipped"]),
            "length_m": row["Length_m"],
            "slope": row["So"],
            "utc": str(d["time"][24])[:19],
            "peak_base_m3s": direct.max(),
            "peak_extended_m3s": connected.max(),
            "peak_change_pct": 100 * (connected.max() / direct.max() - 1),
            "peak_shift_h": connected.argmax() - direct.argmax(),
            "centroid_shift_h": np.arange(144)
            @ (connected / connected.sum() - direct / direct.sum()),
            "relative_l1_pct": 100 * np.abs(diff).sum() / direct.sum(),
            "volume_change_pct": 100 * diff.sum() / direct.sum(),
            "reverse_face_hours": int((d["extended"] < 0).sum()),
            "max_absolute_budget_m3": float(d["error"]),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    networks = sources()
    rows = []
    with (OUT / "receivers.csv").open() as fh:
        for receiver in csv.DictReader(fh):
            data = compare(receiver, networks[receiver["source"]])
            rows.append(data)
            print(time.strftime("%H:%M:%S", time.gmtime()), data, flush=True)
    with (HERE / "boundary.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
