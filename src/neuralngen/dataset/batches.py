"""Shared scheduling for training, plotting and validation."""

import random
from collections import defaultdict

import torch

from .collate import custom_collate


def chunk_bounds(start, stop, warmup, width, stride):
    """Yield scored intervals and rejoin the shared calendar after a gap."""
    i = start + warmup
    while i < stop:
        # All basins use the same chunk boundaries even after missing forcings.
        length = width - (i - warmup) % width if stride == width else width
        end = min(i + length, stop)
        yield i, end
        if end == stop:
            break
        i = end if stride == width else i + stride


def batches(ds, mode, *, persistent=False, shuffle=False, stride=None):
    """Group equally sized chunks. Stateful streams always advance in order."""
    cfg = ds.cfg
    if mode not in ("spatial", "temporal"):
        raise ValueError(f"Unknown batch mode {mode}")
    width = cfg.batch_timesteps
    if stride is None:
        stride = width
    if stride <= 0 or stride > width or (persistent and stride != width):
        raise ValueError("Invalid stride for batching mode")
    groups = defaultdict(list)
    for b in ds.basins:
        for a, z in ds.segments[b]:
            for i, stop in chunk_bounds(a, z, cfg.sequence_length, width, stride):
                warm = (
                    0
                    if persistent and i > a + cfg.sequence_length
                    else cfg.sequence_length
                )
                key = i if mode == "spatial" else (b, i if persistent else 0)
                groups[key, warm, stop - i].append((b, i - warm, stop))
    keys = sorted(groups)
    if shuffle and not persistent:
        random.shuffle(keys)
    for key in keys:
        rows = groups[key]
        if shuffle:
            random.shuffle(rows)
        for offset in range(0, len(rows), cfg.batch_sites):
            part = rows[offset : offset + cfg.batch_sites]
            batch = custom_collate([ds._load_window(*r) for r in part])
            batch["warmup"] = key[1]
            yield batch


def predict_batch(model, batch, device, states=None):
    """Cache detached state by basin and check continuity even if batch order changes."""
    info = batch["x_info"]
    state = None
    if states is not None:
        previous = [states.get(r["gauge_id"]) for r in info]
        previous = [
            p if p is not None and p[0] == r["start"] else None
            for p, r in zip(previous, info)
        ]
        example = next((p for p in previous if p is not None), None)
        if example is not None:
            state = tuple(
                torch.stack(
                    [
                        p[j] if p is not None else torch.zeros_like(example[j])
                        for p in previous
                    ],
                    dim=1,
                )
                for j in (1, 2)
            )
    x = batch["x_d"].to(device)
    s = batch["x_s"].to(device)
    out = model(x, s) if state is None else model(x, s, state=state)
    if states is not None:
        for i, r in enumerate(info):
            states[r["gauge_id"]] = (
                r["start"] + x.shape[1],
                out["h_n"][i].detach().clone(),
                out["c_n"][i].detach().clone(),
            )
    warm = batch["warmup"]
    return out["y_hat"][:, warm:], batch["y"][:, warm:].to(device)
