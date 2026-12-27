"""Trace untouched source states into a standardized, rain-free stress interval."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from inventory import CACHE, HERE, LABELS, N_FIT, ROOT, WARM, YEAR, frozen, panels

from neuralngen.distributed import training as tr

SPLIT = WARM + N_FIT
DAYS = (7, 14, 30, 60, 90, 180, 365)
THRESHOLDS = (0.05, 0.10, 0.30)
DRY = torch.tensor([0.0, 288.0], dtype=torch.double)


def gate_stats(model, attrs, state, weather=DRY):
    """Interrogate one set of gate logits for a prospective forcing sample."""
    h, c = (z[0].double() for z in state)
    x = torch.cat([weather.expand(len(attrs), 2), attrs], 1)
    x = (x - model.input_mean) / model.input_std
    cell = model.network.lstm
    z = torch.nn.functional.linear(
        x, cell.weight_ih_l0.double(), cell.bias_ih_l0.double()
    )
    z += torch.nn.functional.linear(
        h, cell.weight_hh_l0.double(), cell.bias_hh_l0.double()
    )
    i, f, g, _ = z.chunk(4, dim=1)
    increment = i.sigmoid() * g.tanh()
    next_cell = c * f.sigmoid() + increment
    return {
        "cell_max": c.abs().amax(1),
        "cells_100": (c.abs() >= 100).sum(1),
        "cells_1000": (c.abs() >= 1000).sum(1),
        "f_logits_gt16": (f > 16).sum(1),
        "f_logits_gt10": (f > 10).sum(1),
        "f_gt10_accumulating": (
            (f > 10) & (increment.sign() == c.sign()) & (increment.abs() > 0.25)
        ).sum(1),
        "h_rms": h.square().mean(1).sqrt(),
        "cell_max_next": next_cell.abs().amax(1),
    }


def replay(model, epoch, row, folder):
    gauge = row["gauge"]
    source = ROOT / f"runs/regional_v11/e{epoch}/{gauge}_local.npz"
    x, a = row["weather"], row["attributes"]
    n = len(a)
    header = {
        "signature": row["signature"],
        "digest": model.digest().hex(),
        "gauge": gauge,
    }
    target = folder / f"{gauge}.pt"
    if target.exists():
        saved = torch.load(target, map_location="cpu", weights_only=True)
        assert all(saved[k] == v for k, v in header.items())
        return saved["state"]
    output = []
    state = None
    for cut in tr._chunks(0, SPLIT):
        q, state = model(x[None, cut].expand(n, -1, -1), a, state)
        output.append(q)
    with np.load(source) as archive:
        assert all(archive[k].item() == v for k, v in header.items())
        assert archive["divide"].tolist() == row["divide"]
        np.testing.assert_array_equal(
            torch.cat(output, 1).numpy(), archive["local"][:, :SPLIT]
        )
    torch.save(dict(header, state=state), target)
    return state


@torch.no_grad()
def dry(model, attributes, initial):
    """Apply one synthetic year of zero precipitation and constant temperature."""
    n = len(attributes)
    state = initial
    stats = {}
    for k, v in gate_stats(model, attributes, state).items():
        stats[f"begin_{k}"] = v
    output = []
    for cut in tr._chunks(0, YEAR):
        weather = DRY.expand(n, cut.stop - cut.start, -1)
        y, state = model(weather, attributes, state)
        output.append(y)
    q = torch.cat(output, 1).double()
    assert torch.isfinite(q).all() and (q >= 0).all()
    for k, v in gate_stats(model, attributes, state).items():
        stats[f"end_{k}"] = v
    for day in DAYS:
        end = day * 24
        stats[f"day_{day}"] = q[:, end - 168 : end].mean(1)
    stats["year_mm"] = q.sum(1)
    stats["last_30_mm"] = q[:, -720:].sum(1)
    return stats


def trial(epoch, gauges):
    model = frozen(epoch)
    folder = CACHE / "dry" / str(epoch)
    folder.mkdir(exist_ok=True, parents=True)
    for item in panels(gauges):
        start = time.monotonic()
        gauge = item["gauge"]
        dest = folder / f"{gauge}.csv"
        if dest.exists():
            continue
        a = item["attributes"]
        state = replay(model, epoch, item, folder)
        stats = dry(model, a, state)
        with np.load(ROOT / f"runs/regional_v11/e{epoch}/{gauge}_local.npz") as archive:
            y = archive["local"][:, SPLIT:].astype(float)
            p = float(archive["weather"][SPLIT:, 0].sum())
        frame = pd.DataFrame(
            {
                "gauge": gauge,
                "pass_count": LABELS[epoch],
                "divide": item["divide"],
                "weight": item["weights"],
                "validation_p_mm": p,
                "validation_q_mm": y.sum(1),
                "validation_ratio": y.sum(1) / p,
                **stats,
            }
        )
        assert np.isfinite(frame.select_dtypes("number").values).all()
        tmp = dest.with_suffix(".temp")
        frame.to_csv(tmp, index=False)
        tmp.replace(dest)
        print(
            epoch,
            gauge,
            len(a),
            round(time.monotonic() - start, 1),
            round(frame.begin_cell_max.max(), 2),
            round(frame.year_mm.max(), 3),
            round(frame.day_365.max(), 5),
            int((frame.day_365 > 0.05).sum()),
            flush=True,
        )


def summarize():
    data = pd.concat(
        pd.read_csv(p, dtype={"gauge": str})
        for p in sorted((CACHE / "dry").glob("*/*.csv"))
    )
    data = data.sort_values(["pass_count", "gauge", "divide"])
    assert not data.duplicated(["pass_count", "gauge", "divide"]).any()
    data.to_csv(
        HERE / "dry_divides.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for n, f in data.groupby("pass_count"):
        for day in DAYS:
            rate = f[f"day_{day}"]
            row = {
                "pass_count": n,
                "day": day,
                "gauges": f.gauge.nunique(),
                "divides": len(f),
                "start_max_abs_c": f.begin_cell_max.max(),
                "start_rows_c_ge_1000": (f.begin_cell_max >= 1000).sum(),
                "end_rows_c_ge_1000": (f.end_cell_max >= 1000).sum(),
                "median_rate": rate.median(),
                "p95_rate": rate.quantile(0.95),
                "max_rate": rate.max(),
                "max_total_mm": f.year_mm.max(),
                "max_last_30_mm": f.last_30_mm.max(),
            }
            for threshold in THRESHOLDS:
                flagged = rate > threshold
                persistent = f.day_365 > threshold
                tag = f"{threshold:.2f}"
                row[f"rows_gt_{tag}"] = flagged.sum()
                row[f"gauges_gt_{tag}"] = f.loc[flagged, "gauge"].nunique()
                row[f"also_day365_gt_{tag}"] = (persistent & flagged).sum()
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "dry_summary.csv", index=False, float_format="%.9g")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", nargs="+", type=int, default=[3, 1, 2])
    parser.add_argument("--gauges", nargs="+")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize:
        summarize()
    else:
        with torch.no_grad():
            for epoch in args.epochs:
                trial(epoch, args.gauges)
