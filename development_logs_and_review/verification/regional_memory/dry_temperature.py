"""Test the sensitivity of a short dry screen to the chosen air temperature."""

import argparse
import time
from itertools import product

import numpy as np
import pandas as pd
import torch
from inventory import CACHE, HERE, LABELS, frozen, panels

from neuralngen.distributed import training as tr


@torch.no_grad()
def probe(epoch):
    first = time.monotonic()
    model = frozen(epoch)
    folder = CACHE / "dry" / str(epoch)
    out = CACHE / "temperature91" / str(epoch)
    out.mkdir(exist_ok=True, parents=True)
    for row in panels():
        source = folder / f"{row['gauge']}.pt"
        records = folder / f"{row['gauge']}.csv"
        dest = out / records.name
        if dest.exists():
            continue
        snapshot = torch.load(source, weights_only=True, map_location="cpu")
        assert (
            snapshot["digest"] == model.digest().hex()
            and snapshot["signature"] == row["signature"]
        )
        frame = pd.read_csv(records, dtype={"gauge": str})
        assert (
            frame["divide"].tolist() == row["divide"]
            and frame.pass_count.eq(LABELS[epoch]).all()
        )
        sub = frame[
            ["gauge", "pass_count", "divide", "day_365", "validation_ratio"]
        ].copy()
        a = row["attributes"]
        for temp in (278, 288, 298):
            dry = torch.tensor([0.0, float(temp)], dtype=torch.double)
            state = snapshot["state"]
            y = []
            for cut in tr._chunks(0, 91 * 24):
                q, state = model(dry.expand(len(a), cut.stop - cut.start, 2), a, state)
                y.append(q)
            q = torch.cat(y, 1).double()
            for day in (30, 91):
                stop = 24 * day
                sub[f"day{day}_{temp}K"] = q[:, stop - 168 : stop].mean(1).numpy()
        np.testing.assert_allclose(
            sub["day30_288K"], frame["day_30"], rtol=1e-9, atol=1e-12
        )
        assert np.isfinite(sub.select_dtypes("number").values).all()
        sub.to_csv(dest, index=False)
    print("screened", epoch, round(time.monotonic() - first, 2), flush=True)


def summarize():
    data = pd.concat(
        pd.read_csv(p, dtype={"gauge": str})
        for p in sorted((CACHE / "temperature91").glob("*/*.csv"))
    )
    assert not data.duplicated(["pass_count", "gauge", "divide"]).any()
    data = data.sort_values(["pass_count", "gauge", "divide"])
    data.to_csv(
        HERE / "dry_temperature.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for prior, frame in data.groupby("pass_count"):
        assert frame.gauge.nunique() == 41 and len(frame) == 2348
        for day, threshold in product((30, 91), (0.05, 0.1, 0.3)):
            rates = frame[[f"day{day}_{temp}K" for temp in (278, 288, 298)]]
            above = rates > threshold
            rows.append(
                {
                    "pass_count": prior,
                    "day": day,
                    "threshold": threshold,
                    "at_278": above.iloc[:, 0].sum(),
                    "at_288": above.iloc[:, 1].sum(),
                    "at_298": above.iloc[:, 2].sum(),
                    "any": above.any(axis=1).sum(),
                    "all": above.all(axis=1).sum(),
                    "max_278": rates.iloc[:, 0].max(),
                    "max_288": rates.iloc[:, 1].max(),
                    "max_298": rates.iloc[:, 2].max(),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(
        HERE / "dry_temperature_summary.csv", index=False, float_format="%.9g"
    )
    print(summary.round(5).to_string(index=False))


@torch.no_grad()
def followups():
    """Continue every row above 0.10 at 13 weeks under each diagnostic temperature."""
    full = pd.read_csv(HERE / "dry_temperature.csv.gz", dtype={"gauge": str})
    temperatures = (278, 288, 298)
    columns = [f"day91_{t}K" for t in temperatures]
    flagged = full[full[columns].gt(0.10).any(axis=1)]
    rows = []
    for count, frame in flagged.groupby("pass_count"):
        epoch = {v: k for k, v in LABELS.items()}[count]
        model = frozen(epoch)
        for g, group in frame.groupby("gauge"):
            data = next(panels([g]))
            saved = torch.load(
                CACHE / "dry" / str(epoch) / f"{g}.pt",
                weights_only=True,
                map_location="cpu",
            )
            assert (
                saved["digest"] == model.digest().hex()
                and saved["signature"] == data["signature"]
            )
            indices = [data["divide"].index(d) for d in group["divide"]]
            state = tuple(v[:, indices].repeat_interleave(3, 1) for v in saved["state"])
            a = data["attributes"][indices].repeat_interleave(3, 0)
            weather = torch.tensor(
                [[0.0, t] for t in temperatures], dtype=torch.double
            ).repeat(len(indices), 1)
            out = []
            for cut in tr._chunks(0, 3 * 365 * 24):
                y, state = model(
                    weather[:, None].expand(-1, cut.stop - cut.start, -1), a, state
                )
                out.append(y)
            q = torch.cat(out, 1).double()
            for i, (d, t) in enumerate(product(group["divide"], temperatures)):
                rec = {"pass_count": count, "gauge": g, "divide": d, "temperature": t}
                for day in (30, 91, 365, 730, 1095):
                    end = 24 * day
                    rec[f"day_{day}"] = float(q[i, end - 168 : end].mean())
                reference = group.loc[group["divide"].eq(d), f"day91_{t}K"].item()
                rec["delta_91"] = rec["day_91"] - reference
                rec["third_year_mm"] = float(q[i, -8760:].sum())
                rows.append(rec)
    results = pd.DataFrame(rows)
    assert np.isfinite(results.select_dtypes("number").values).all()
    results.to_csv(HERE / "dry_followups.csv", index=False, float_format="%.10g")
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, nargs="+", default=[3, 1, 2])
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--followups", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.followups:
        followups()
    elif args.summarize:
        summarize()
    else:
        for e in args.epochs:
            probe(e)
