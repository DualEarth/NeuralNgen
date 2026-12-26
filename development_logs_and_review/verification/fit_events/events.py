"""Attribute frozen 52-week fitting scores to fixed, observation-only partitions."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROUTED = OUT.parents[2] / "runs/fit_dynamics/routed"
RUN = ["panel", "offset", "tag", "seed"]
KEYS = RUN + ["epoch", "mode", "part", "weeks"]


def partitions(y):
    if y.shape != (6, 52 * 168) or np.isinf(y).any():
        raise ValueError(
            "Expected six gauges with 52 weeks of finite or missing depths"
        )
    valid = np.isfinite(y)
    hours = valid.sum(axis=1)
    if (hours < 2).any() or (np.nanmax(y, axis=1) == np.nanmin(y, axis=1)).any():
        raise ValueError("Each gauge needs at least two different valid observations")
    centered = np.where(valid, y - np.nanmean(y, axis=1, keepdims=True), 0) ** 2
    if (centered.sum(axis=1) <= 0).any() or (y[valid] < 0).any():
        raise ValueError("Scores require variable, nonnegative observed depth")
    # Same pooled ranking as fit_inputs.md. All gauges share weekly boundaries.
    weekly = centered.reshape(6, 52, 168).sum(axis=2) / hours[:, None]
    top = np.argsort(-weekly.sum(axis=0), kind="stable")[:3]
    wet = np.isin(np.arange(y.shape[1]) // 168, top)[None, :]
    peaks = np.zeros_like(valid)
    for i, n in enumerate(hours):
        order = np.argsort(-y[i], kind="stable")  # NaNs sort last.
        peaks[i, order[: (n + 99) // 100]] = True
    masks = {
        "all": valid,
        "top3": valid & wet,
        "rest49": valid & ~wet,
        "top1pct": peaks,
        "rest99pct": valid & ~peaks,
    }
    return centered, masks, " ".join(map(str, top + 1))


def lag_hours(obs, pred):
    """Positive lag means the predicted flow follows the observation."""
    obs = obs[24:-24]
    ok = np.isfinite(obs)
    if ok.sum() < 2 or np.ptp(obs[ok]) == 0:
        return np.nan
    x = obs[ok] - obs[ok].mean()
    p = np.lib.stride_tricks.sliding_window_view(pred, 49)[ok]
    variable = np.ptp(p, axis=0) > 0
    p -= p.mean(axis=0)
    scale = np.sqrt(np.sum(x * x) * np.sum(p * p, axis=0))
    r = np.divide(
        np.sum(p * x[:, None], axis=0),
        scale,
        out=np.full(49, np.nan),
        where=variable & (scale > 0),
    )
    if np.isnan(r).all():
        return np.nan
    candidates = np.flatnonzero(r == np.nanmax(r)) - 24
    return candidates[np.argmin(abs(candidates))]


def analyze(run, scores, references):
    first = scores[scores.epoch == 0]
    if first.gauge.nunique() != 6 or scores[RUN].drop_duplicates().shape[0] != 1:
        raise ValueError(f"Expected one six-gauge run with epoch zero in {run}")
    expected = {f"replay_{e:03d}.npz" for e in scores.epoch.unique()}
    if expected != {p.name for p in run.glob("replay_*.npz")}:
        raise ValueError(f"Epoch mismatch between archives and scores in {run}")
    panel, offset, tag, seed = first.iloc[0][RUN]
    with np.load(run / "replay_000.npz", allow_pickle=False) as archive:
        y = archive["y"]
    centered, masks, weeks = partitions(y)
    tss = centered.sum(axis=1)
    gauges = first.gauge.to_numpy()
    ref = references.setdefault((panel, offset), (gauges, y))
    np.testing.assert_array_equal(gauges, ref[0])
    np.testing.assert_array_equal(y, ref[1])
    baseline = {}
    for epoch, rows in scores.groupby("epoch", sort=True):
        np.testing.assert_array_equal(rows.gauge.to_numpy(), gauges)
        np.testing.assert_array_equal(rows.hours.to_numpy(), masks["all"].sum(axis=1))
        with np.load(run / f"replay_{epoch:03d}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["y"], y)
            for mode, key, prefix in [("direct", "a", "local_"), ("routed", "q", "")]:
                pred = archive[key]
                if pred.shape != y.shape or not np.isfinite(pred).all():
                    raise ValueError(
                        f"Invalid {mode} predictions in {run} epoch {epoch}"
                    )
                error = np.where(masks["all"], pred - y, 0)
                squared = error**2
                if epoch == 0:
                    baseline[mode] = squared
                for name, mask in masks.items():
                    sse = (squared * mask).sum(axis=1)
                    saved = (baseline[mode] * mask).sum(axis=1) - sse
                    target = (centered * mask).sum(axis=1)
                    nse = (target - sse) / tss
                    lag = np.nan
                    if name == "all":
                        bias = 100 * error.sum(axis=1) / np.nansum(y, axis=1)
                        np.testing.assert_allclose(
                            nse, rows[prefix + "nse"], rtol=1e-10, atol=1e-11
                        )
                        np.testing.assert_allclose(
                            bias, rows[prefix + "bias"], rtol=1e-10, atol=1e-11
                        )
                        lag = [lag_hours(a, b) for a, b in zip(y, pred)]
                    yield pd.DataFrame(
                        {
                            "panel": panel,
                            "offset": offset,
                            "tag": tag,
                            "seed": seed,
                            "epoch": epoch,
                            "mode": mode,
                            "part": name,
                            "weeks": weeks,
                            "gauge": gauges,
                            "hours": mask.sum(axis=1),
                            "tss_fraction": target / tss,
                            "nse": nse,
                            "nse_change": saved / tss,
                            "sse": sse,
                            "sse_saved": saved,
                            "lag_h": lag,
                        }
                    )


def main():
    frames, references = [], {}
    for marker in sorted(ROUTED.glob("*/done")):
        run = marker.parent
        scores = pd.read_csv(run / "scores.csv", dtype={"gauge": str, "tag": str})
        if scores.panel.iloc[0] in ("mixed", "coast") and scores.years.iloc[0] == 1:
            frames.extend(analyze(run, scores, references))
    if not frames:
        raise SystemExit(f"No completed 52-week mixed or coast runs in {ROUTED}")
    gauges = pd.concat(frames, ignore_index=True)
    agg = {
        "hours": "sum",
        "tss_fraction": "mean",
        "nse": "mean",
        "nse_change": "mean",
        "sse": "sum",
        "sse_saved": "sum",
    }
    full = gauges[gauges.part == "all"]
    for left, right in [("top3", "rest49"), ("top1pct", "rest99pct")]:
        parts = [
            gauges.loc[gauges.part == k, list(agg)].to_numpy() for k in (left, right)
        ]
        np.testing.assert_allclose(sum(parts), full[list(agg)], rtol=1e-10, atol=1e-10)
    panels = gauges.groupby(KEYS, as_index=False, sort=False).agg(agg)
    gauges.to_csv(OUT / "gauges.csv", index=False, float_format="%.12g")
    panels.to_csv(OUT / "panels.csv", index=False, float_format="%.12g")
    print(
        f"Verified {len(full)} direct and routed gauge scores. Wrote both tables to {OUT}"
    )


if __name__ == "__main__":
    main()
