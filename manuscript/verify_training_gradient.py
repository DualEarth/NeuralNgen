"""Check the end-to-end routed derivative on wet training windows with fixed initial states."""

import argparse
import csv
from pathlib import Path

import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import load_study
from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent
BASINS = ("carmel", "arroyo_seco")


def wettest(study, windows):
    areas = torch.tensor(study.domain.network.area_km2, dtype=torch.double)
    mm = study.domain.forcing[:, :, 0].double()
    rainfall = (areas / areas.sum()) @ mm
    totals = torch.stack([rainfall[w].sum() for w in windows])
    i = int(totals.argmax())
    return windows[i], totals[i].item()


def initial_state(region, start):
    """Replay only the 720 hours preceding the chosen window, once."""
    with torch.no_grad():
        result = [None] * len(region.systems)
        for w in tr._chunks(start - 720, start):
            outputs = tr._advance(
                region.systems, [s.domain for s in region.studies], result, w
            )
            result = [out.state for out in outputs]
    return result


def objective(region, states, window, count):
    ys = [s.observed[:, window] for s in region.studies]
    assert all(torch.isfinite(y).any() for y in ys)
    outputs = tr._advance(
        region.systems,
        [s.domain for s in region.studies],
        states,
        window,
        [True] * len(ys) if torch.is_grad_enabled() else None,
    )
    terms = []
    for i, (s, y, out) in enumerate(zip(region.studies, ys, outputs)):
        p = s.gauge_discharge(out.discharge_m3s)
        error = tr._loss_contribution(p, y, region.scales[i][:, None], region.counts[i])
        terms.append(count * error * (len(s.gauges) / region.gauges))
    return sum(terms), torch.cat([out.local_mm_h for out in outputs]).detach()


def verify(data, config):
    studies = [load_study(data / name / "inputs/case.json") for name in BASINS]
    region = tr._Region(studies, device="cuda")
    region.prepare_routing(required="cuda:0")
    frozen = OWPLSTM.from_owp(config)
    if region.input_signature != frozen.fit_signature:
        raise ValueError("Expected an export from the two-basin fit")
    # This archived unswitched v8 fit used the pooled depth deviation
    # to set the gauge offsets. Keep its published objective reproducible.
    pooled_std = region.local.output_std.cpu()
    region.scales = tuple(s.gauge_scales(pooled_std) for s in region.studies)
    region.local.load_state_dict(frozen.state_dict())
    # cuDNN retains its backward workspace only in training mode.
    region.local.train()
    region.local.network.dropout.eval()
    windows = tr._training_windows(studies[0].train)
    net = region.local.network
    for name, study in zip(BASINS, studies):
        window, rainfall = wettest(study, windows)
        states = initial_state(region, window.start)
        net.zero_grad(set_to_none=True)
        loss, depths = objective(region, states, window, len(windows))
        loss.backward()
        for block, layer in (("recurrent", net.lstm), ("readout", net.head)):
            params = list(layer.parameters())
            originals = [p.detach().clone() for p in params]
            norm = torch.nn.utils.parameters_to_vector([p.grad for p in params]).norm()
            assert torch.isfinite(norm) and norm > 0
            for eps in (1e-3, 5e-4, 2e-4, 1e-4):
                signs = []
                values = []
                with torch.no_grad():
                    for sign in (1, -1):
                        for p, x in zip(params, originals):
                            p.copy_(x + (sign * eps) * (p.grad / norm))
                        value, perturbed = objective(
                            region, states, window, len(windows)
                        )
                        values.append(value.item())
                        signs.append(perturbed > 0)
                    for p, x in zip(params, originals):
                        p.copy_(x)
                fd = (values[0] - values[1]) / (2 * eps)
                score = 100 * abs(fd - norm.item()) / max(abs(fd), norm.item())
                yield {
                    "selection_basin": name,
                    "start_utc": str(study.domain.times[window.start]),
                    "length_h": window.stop - window.start,
                    "precip_mm": rainfall,
                    "parameters": block,
                    "perturbation": eps,
                    "loss": loss.item(),
                    "local_values": depths.numel(),
                    "changed_positive": int((signs[0] != signs[1]).sum().item()),
                    "gradient_norm": norm.item(),
                    "finite_difference": fd,
                    "relative_difference_pct": score,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument(
        "--model",
        type=Path,
        default=HERE.parent / "runs/carmel_arroyo_seco/epoch-009/config.yml",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected IEEE precision in the linear readout")
    if not torch.backends.cudnn.allow_tf32:
        raise ValueError("Expected the original cuDNN TF32 policy on entry")
    rows = []
    for flag in (True, False):
        policy = {} if flag else {"cudnn_rnn_precision": "ieee"}
        with tr._recurrent_precision(policy):
            for record in verify(args.data, args.model):
                rows.append({"cudnn_tf32": flag, **record})
    with (HERE / "data/training_gradient.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
