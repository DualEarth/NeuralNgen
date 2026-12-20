"""One score per basin and target, with a unique prediction per timestamp."""

import numpy as np
import pandas as pd
import torch

from neuralngen.dataset import dataset_class
from neuralngen.dataset.batches import batches, predict_batch
from neuralngen.dataset.normalization import runoff_mmday_to_cms, runoff_mmhr_to_cms
from neuralngen.utils.performance_measures import nse


@torch.no_grad()
def evaluate(model, dataset, device="cpu", mode=None, persistent=None):
    cfg = dataset.cfg
    mode = mode or getattr(
        cfg, "validation_batch_mode", getattr(cfg, "batch_mode", "spatial")
    )
    if persistent is None:
        persistent = getattr(cfg, "persistent_state", False)
    states = {} if persistent else None
    model.eval()
    frames = []
    for batch in batches(dataset, mode, persistent=persistent):
        pred, obs = predict_batch(model, batch, device, states)
        pred, obs = pred.cpu().numpy(), obs.cpu().numpy()
        for i, meta in enumerate(batch["x_info"]):
            dates = meta["dates"][batch["warmup"] :]
            for j, target in enumerate(cfg.target_variables):
                stats = dataset.target_scalers.get(target, {"mean": 0, "std": 1})
                scale = stats["std"] or 1.0
                y = obs[i, :, j].astype(float) * scale + stats["mean"]
                p = pred[i, :, j].astype(float) * scale + stats["mean"]
                frame = pd.DataFrame(
                    {
                        "basin": meta["gauge_id"],
                        "date": dates,
                        "target": target,
                        "observed": y,
                        "predicted": p,
                    }
                )
                if target in ("QObs(mm/d)", "QObs(mm/h)"):
                    convert = (
                        runoff_mmday_to_cms
                        if target == "QObs(mm/d)"
                        else runoff_mmhr_to_cms
                    )
                    for name in ("observed", "predicted"):
                        frame[name + "_cfs"] = (
                            convert(frame[name], meta["basin_area_km2"])
                            / 0.028316846592
                        )
                frames.append(frame)
    keys = ["basin", "target", "date"]
    predictions = (
        pd.concat(frames, ignore_index=True).sort_values(keys, ignore_index=True)
        if frames
        else pd.DataFrame(columns=keys + ["observed", "predicted"])
    )
    if predictions.duplicated(keys).any():
        raise RuntimeError("Overlapping evaluation predictions")
    grouped = predictions.groupby(["basin", "target"]).indices
    rows = []
    for b in dataset.basins:
        for t in cfg.target_variables:
            part = predictions.iloc[grouped.get((b, t), [])]
            valid = part.dropna(subset=["observed"])
            score = nse(valid.observed, valid.predicted)
            reason = "ok"
            if part.empty:
                reason = "insufficient contiguous forcing history"
            elif not np.isfinite(part.predicted.to_numpy(dtype=float)).all():
                reason = "nonfinite prediction"
                score = np.nan
            elif valid.empty:
                reason = "missing observations"
            elif not np.isfinite(score):
                reason = "constant observations or undefined NSE"
            rows.append(
                {
                    "basin": b,
                    "target": t,
                    "nse": score,
                    "status": reason,
                    "n_predictions": len(part),
                    "n_obs": len(valid),
                    "n_valid_pairs": int(
                        np.isfinite(valid.predicted.to_numpy(dtype=float)).sum()
                    ),
                    "first_date": valid.date.min(),
                    "last_date": valid.date.max(),
                }
            )
    return pd.DataFrame(rows), predictions


def report(metrics):
    for t, group in metrics.groupby("target"):
        good = group[group.status == "ok"]
        print(
            f"{t} | scored {len(good)}/{len(group)} basins | mean NSE {good.nse.mean():.5f} | median {good.nse.median():.5f}"
        )
        for r in group[group.status != "ok"].itertuples():
            print(f"{r.basin} | {r.status}")


def validate_epoch(
    model,
    cfg,
    device="cpu",
    run_dir=None,
    dataset=None,
    mode=None,
    period="validation",
    metrics_path=None,
):
    if dataset is None:
        dataset = dataset_class(cfg)(cfg, period=period, run_dir=run_dir)
    metrics, _ = evaluate(model, dataset, device, mode)
    report(metrics)
    if metrics_path is not None:
        metrics.to_csv(metrics_path, index=False)
    if len(cfg.target_variables) == 1:
        return dict(zip(metrics.basin, metrics.nse))
    return metrics.set_index(["basin", "target"]).nse.to_dict()
