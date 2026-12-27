"""One direct lumped comparison for the four-input distributed pilot."""

from copy import deepcopy

import numpy as np
import pandas as pd
import response_fit
import torch

from neuralngen.distributed.data import GAUGE_OFFSET_MM_H, new_regional_model
from neuralngen.distributed.diagnostics import (
    _bias_summary,
    apply_scales,
    gauge_metrics,
)
from neuralngen.distributed.optimization import signed_epochs
from neuralngen.distributed.training import (
    EPOCHS,
    SEED,
    _chunks,
    _recurrent_precision,
    _training_windows,
)


def _inputs(studies):
    """Use each gauge's common weather and one area-weighted terrain vector."""
    attributes = []
    weather = []
    for study in studies:
        d = study.domain
        if len(study.gauges) != 1 or not torch.equal(
            d.forcing, d.forcing[:1].expand_as(d.forcing)
        ):
            raise ValueError("Expected a single outlet with basin-average weather")
        w = (
            torch.tensor(d.network.area_km2, dtype=torch.double)
            / study.gauges[0].area_km2
        )
        if abs(w.sum() - 1) > 1e-8:
            raise ValueError("The pilot gauge must cover the entire network")
        weather.append(d.forcing[0])
        attributes.append(w @ d.attributes)
    return torch.stack(weather), torch.stack(attributes)


@torch.no_grad()
def _predict(model, x, attributes, start, stop):
    """Replay all preceding weather with frozen weights and no negative runoff."""
    state = None
    model.eval()
    output = []
    for window in _chunks(0, stop):
        q, state = model(x[:, window], attributes, state)
        if window.stop > start:
            output.append(q[:, max(0, start - window.start) :].double())
    return torch.cat(output, dim=1)


def _initialize(studies, device, x, a):
    """Start either control with the same seed and fitting-only moments."""
    torch.random.default_generator.manual_seed(SEED)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(SEED)
    model = new_regional_model(studies).to(device)
    fit = studies[0].train
    # Match the output transform but estimate input moments at lumped resolution.
    with torch.no_grad():
        model.input_mean[:2] = x[:, fit].mean((0, 1))
        model.input_std[:2] = x[:, fit].std((0, 1), unbiased=False)
        model.input_mean[2:] = a.mean(0)
        model.input_std[2:] = a.std(0, unbiased=False)
        constant = model.input_std == 0
        model.input_std[constant] = 1
        model.network.lstm.weight_ih_l0[:, constant] = 0
    return model


def _validate(model, studies, x, a, gauges, discharge_scales):
    val = studies[0].validation
    q = _predict(model, x, a, val.start, val.stop)
    predictions = _series(studies, q.cpu(), val)
    scores = gauge_metrics(pd.concat(predictions, ignore_index=True))
    apply_scales(scores, gauges, discharge_scales)
    if not scores.valid.any():
        raise ValueError("No validation labels for the lumped control")
    return {
        "validation_loss": float(scores.normalized_mse.mean()),
        "median_nse": float(scores.nse.median()),
        **_bias_summary(scores),
    }


def fit_control(studies, device):
    """Select the first minimum validation loss using only the eight source cases."""
    device = torch.device(device)
    x, a = (v.to(device) for v in _inputs(studies))
    model = _initialize(studies, device, x, a)
    fit = studies[0].train

    labels = torch.cat([s.observed_depth() for s in studies])
    scales = (
        torch.stack(
            [y[y.isfinite()].std(unbiased=False) for y in labels[:, fit].to(device)]
        )[:, None]
        + GAUGE_OFFSET_MM_H
    )
    gauges = [s.gauges[0] for s in studies]
    discharge_scales = torch.cat([s.gauge_scales() for s in studies])
    history = []
    best = None
    best_loss = float("inf")
    precision = {"cudnn_rnn_precision": "ieee"} if x.is_cuda else {}
    with _recurrent_precision(precision):
        for row in signed_epochs(
            model,
            _training_windows(fit),
            EPOCHS,
            weather=lambda w: x[:, w],
            attributes=a,
            weights=torch.eye(len(studies), dtype=torch.double, device=device),
            targets=labels[:, fit],
            scales=scales,
        ):
            row.update(_validate(model, studies, x, a, gauges, discharge_scales))
            history.append(row)
            if row["validation_loss"] < best_loss:
                best_loss = row["validation_loss"]
                best = deepcopy(model).cpu()
    return best, pd.DataFrame(history)


def fit_response_control(studies, device):
    """Match distributed pass counts with one independent state per outlet."""
    device = torch.device(device)
    fit = response_fit._aligned_period(studies)
    weather, terrain = _inputs(studies)
    x, a = weather[:, : fit.stop].to(device), terrain.to(device)
    model = _initialize(studies, device, x, a)
    targets = torch.cat([s.observed_depth()[:, fit] for s in studies])
    gauges = [s.gauges[0] for s in studies]
    discharge_scales = torch.cat([s.gauge_scales() for s in studies])
    # Each lumped depth already describes its entire gauge drainage area.
    weights = torch.eye(len(studies), dtype=torch.double, device=device)
    identity = np.zeros((len(studies), response_fit.TAPS))
    identity[:, 0] = 1
    history = []
    best = None
    best_loss = float("inf")

    def evaluate(row, optimizer, order):
        nonlocal best, best_loss
        count = offset + row["pass"]
        if count not in response_fit.MILESTONES:
            return
        frozen = deepcopy(model).cpu()
        score = _validate(frozen, studies, weather, terrain, gauges, discharge_scales)
        history.append(
            {
                "epoch": len(history) + 1,
                "pass_count": count,
                **score,
            }
        )
        if score["validation_loss"] < best_loss:
            best_loss = score["validation_loss"]
            best = frozen

    precision = {"cudnn_rnn_precision": "ieee"} if x.is_cuda else {}
    with _recurrent_precision(precision):
        for offset, kernels in ((0, None), (response_fit.PASSES, identity)):
            response_fit._fit_arrays(
                model, fit, SEED, x, a, weights, targets, kernels, on_pass=evaluate
            )
    return best, pd.DataFrame(history)


def predict_control(model, probes):
    weather, attributes = _inputs(probes)
    start = probes[0].validation.start
    stop = probes[0].test.stop
    q = _predict(model, weather, attributes, start, stop)
    return _series(probes, q, slice(start, stop))


def _series(studies, q, period):
    for study, depth in zip(studies, q):
        g = study.gauges[0]
        yield pd.DataFrame(
            {
                "time": study.domain.times[period],
                "location_id": g.location_id,
                "observed_m3s": study.observed[0, period].numpy(),
                "predicted_m3s": depth.numpy() * g.area_km2 / 3.6,
            }
        )
