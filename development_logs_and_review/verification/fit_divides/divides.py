"""Compare local depth and its spatial allocation in frozen training replays."""

import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FIT = ROOT / "runs/fit_dynamics"
KEYS = ["panel", "offset", "seed", "tag", "epoch"]


@lru_cache(None)
def layout(name, offset):
    """Archive forcing totals and membership once per panel and calendar."""
    path = OUT / f"layout_{name}_{offset}.csv"
    if not path.exists():
        sys.path[:0] = [str(FIT), str(ROOT / "src")]
        from panel import panel, upstream_weights

        studies, gauges = panel(name, years=1, offset=offset)
        data = []
        for s in studies:
            net = s.domain.network
            p = s.domain.forcing[:, :, 0].numpy()
            data.append(
                pd.DataFrame(
                    {
                        "divide": net.divide_ids,
                        "area_km2": net.area_km2,
                        "precip_mm": p[:, s.train].sum(axis=1),
                        "spinup_mm": p[:, : s.train.start].sum(axis=1),
                    }
                )
            )
        df = pd.concat(data, ignore_index=True)
        df[["w_" + g for g in gauges]] = upstream_weights(studies).numpy().T
        df.to_csv(path, index=False)
    df = pd.read_csv(path, float_precision="round_trip")
    weights = df.filter(regex="^w_")
    w = weights.to_numpy().T
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-10)
    if not df["divide"].is_unique or (w.sum(axis=0) <= 0).any():
        raise ValueError(f"Duplicate or unassigned divide in {path}")
    return df, [col[2:] for col in weights], w


def ratio(x, y):
    """An absent denominator has no defined share or relative change."""
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def diagnose(run, scores, key):
    name, offset, _, _, epoch = key
    meta = dict(zip(KEYS, key))
    df, gauges, w = layout(name, offset)
    np.testing.assert_array_equal(scores.gauge.to_numpy(), gauges)
    checkpoint = run / f"check_{epoch:03d}.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    norm = float(state["network.head.weight"].double().norm())
    with np.load(run / f"replay_{epoch:03d}.npz", allow_pickle=False) as a:
        x = a["local"]
        if x.shape != (len(df), 8736) or not np.isfinite(x).all() or x.min() < 0:
            raise ValueError(f"Invalid local depths for {key}")
        np.testing.assert_allclose(w @ x, a["a"], atol=1e-11, rtol=1e-10)
    depth = x.sum(axis=1)
    dry = (x == 0).mean(axis=1)
    np.testing.assert_allclose(dry.mean(), scores.dry_local, atol=1e-12)
    rain = df.precip_mm.to_numpy()
    runoff_ratio = ratio(depth, rain)
    divides = pd.DataFrame(
        dict(
            **meta,
            divide=df["divide"],
            depth_mm=depth,
            depth_over_precip=runoff_ratio,
            dry_fraction=dry,
        )
    )

    total = w @ depth
    share = ratio(w * depth, total[:, None])
    tv = np.abs(share - w).sum(axis=1) / 2
    effective = ratio(total**2, w @ depth**2)
    nse = scores.nse.to_numpy()
    gauge = pd.DataFrame(
        dict(
            **meta,
            gauge=gauges,
            routed_nse=nse,
            area_mean_depth_mm=total,
            depth_over_precip=ratio(total, w @ rain),
            dry_fraction=w @ dry,
            area_tv=tv,
            effective_area_fraction=effective,
            largest_share=share.max(axis=1),
        )
    )
    summary = dict(
        **meta,
        median_nse=np.median(nse),
        passed=scores.good.sum(),
        head_norm=norm,
        head_norm_mm_h=norm * float(state["output_std"]),
        divides=len(df),
        dry_fraction=dry.mean(),
        all_dry=(depth == 0).sum(),
        over_precip=(depth > rain).sum(),
        over_precip_and_spinup=(depth > rain + df.spinup_mm.to_numpy()).sum(),
        max_depth_over_precip=divides.depth_over_precip.max(),
        median_area_tv=gauge.area_tv.median(),
        median_effective_area=gauge.effective_area_fraction.median(),
        min_effective_area=gauge.effective_area_fraction.min(),
    )
    return summary, gauge, divides, (depth, share, nse, checkpoint)


def comparisons(snapshots):
    """Pair adjusted heads with their source, and match seeds within a recipe."""
    for key, (depth, share, nse, checkpoint) in snapshots.items():
        name, offset, seed, tag, epoch = key
        references = []
        head = re.fullmatch(r"head_e(\d+)_it\d+", tag)
        if head and epoch == 0:
            references.append(("head", (name, offset, seed, "v9", int(head[1]))))
        if seed == 902:
            references.append(("seed", (name, offset, 101, tag, epoch)))
        for kind, ref in references:
            if ref not in snapshots:
                if kind == "head":
                    raise ValueError(f"Missing parent checkpoint {ref} for {key}")
                continue
            old, old_share, old_nse, source = snapshots[ref]
            if kind == "head":
                a, b = [
                    torch.load(p, map_location="cpu", weights_only=True)
                    for p in (checkpoint, source)
                ]
                for k in a:
                    if not k.startswith("network.head."):
                        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
            _, gauges, w = layout(name, offset)
            mean = w @ ((depth + old) / 2)
            yield pd.DataFrame(
                dict(
                    **dict(zip(KEYS, key)),
                    kind=kind,
                    from_seed=ref[2],
                    from_tag=ref[3],
                    from_epoch=ref[4],
                    gauge=gauges,
                    nse_change=nse - old_nse,
                    relative_depth_change=ratio(w @ (depth - old), mean),
                    relative_local_difference=ratio(w @ np.abs(depth - old), mean),
                    share_tv=np.abs(share - old_share).sum(axis=1) / 2,
                )
            )


def main():
    torch.set_num_threads(1)
    summaries, gauges, divides, snapshots = [], [], [], {}
    for marker in sorted((FIT / "routed").glob("*/done")):
        run = marker.parent
        scores = pd.read_csv(run / "scores.csv", dtype={"gauge": str, "tag": str})
        if scores.panel.iloc[0] not in ("coast", "mixed") or scores.years.iloc[0] != 1:
            continue
        for key, rows in scores.groupby(KEYS):
            if key in snapshots:
                raise ValueError(f"Duplicate replay {key}")
            summary, gauge, local, snapshots[key] = diagnose(run, rows, key)
            summaries.append(summary)
            gauges.append(gauge)
            divides.append(local)
    if not summaries:
        raise SystemExit("No completed 52-week coastal or mixed replays")
    pairs = list(comparisons(snapshots))
    tables = {
        "panels": pd.DataFrame(summaries),
        "gauges": pd.concat(gauges),
        "divides": pd.concat(divides),
        "comparisons": pd.concat(pairs) if pairs else pd.DataFrame(),
    }
    for label, data in tables.items():
        data.to_csv(OUT / f"{label}.csv", index=False, float_format="%.12g")
    print(f"Verified {len(summaries)} replays and {len(pairs)} matched pairs in {OUT}")


if __name__ == "__main__":
    main()
