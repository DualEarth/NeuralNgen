"""Investigate the zero derivative on one dry headwater in the peak tests."""

import csv

import numpy as np
import torch
from directions import read_tangent
from events import HERE, OUT, ROOT, SOURCE, SaintVenant, sources, storm

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import TRAINING_CFL_FACTOR
from neuralngen.distributed.training import _chunks

GAUGE = "11473900"
DIVIDE = "cat-3309905"


def write(name, rows):
    with (HERE / f"{name}.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def activity(nets):
    rows = []
    for stage in (1, 2, 3):
        for g, net in nets.items():
            with np.load(ROOT / f"runs/regional_v11/e{stage}/{g}_local.npz") as d:
                np.testing.assert_array_equal(d["divide"], net.divide_ids)
                x = d["local"][:, 744:24816]
                active = (x > 0).mean(1)
                rows.append(
                    {
                        "stage": stage,
                        "gauge": g,
                        "divides": len(net),
                        "less_than_1pct": int((active < 0.01).sum()),
                        "less_than_10pct": int((active < 0.1).sum()),
                        "all_zero": int((active == 0).sum()),
                        "min_hour_fraction": active.min(),
                        "mean_hour_fraction": active.mean(),
                    }
                )
    write("activity", rows)


@torch.no_grad()
def head(net, t):
    i = net.divide_ids.index(DIVIDE)
    rows = []
    for stage in (1, 2, 3):
        with np.load(ROOT / f"runs/regional_v11/e{stage}/{GAUGE}_local.npz") as d:
            x = torch.tensor(d["weather"])[None]
            static = torch.tensor(d["attributes"][i : i + 1])
            model = (
                OWPLSTM.from_owp(SOURCE / f"epoch-{stage:03d}/config.yml")
                .cpu()
                .eval()
                .requires_grad_(False)
            )
            assert model.digest().hex() == str(d["digest"])
            state = None
            series = []
            for chunk in _chunks(0, t + 120):
                prediction, state = model.signed_runoff(x[:, chunk], static, state)
                series.append(prediction)
            linear = torch.cat(series, 1)[0].numpy()
            archive = d["local"][i, : t + 120]
            single_error = float(np.max(np.abs(linear.clip(0) - archive)))
            # Reproduce the original spatial batch and chunk alignment.
            batch = x.expand(len(net), -1, -1)
            attributes = torch.tensor(d["attributes"])
            state = None
            series = []
            for chunk in _chunks(0, 24816):
                prediction, state = model.signed_runoff(
                    batch[:, chunk], attributes, state
                )
                series.append(prediction[i])
                if chunk.stop >= t + 120:
                    break
            linear = torch.cat(series)[: t + 120].numpy()
            batch_error = float(np.max(np.abs(linear.clip(0) - archive)))
            print(stage, "batch", batch_error, "standalone", single_error, flush=True)
            np.testing.assert_array_equal(linear.clip(0), archive)
            rows.append(
                {
                    "stage": stage,
                    "gauge": GAUGE,
                    "divide": DIVIDE,
                    "batch_max_abs_mm_h": batch_error,
                    "single_divide_max_abs_mm_h": single_error,
                    "timestamp": str(d["time"][t])[:19],
                    "active_fit_hours": int((d["local"][i, 744:24816] > 0).sum()),
                    "precip_mm_h": float(x[0, t, 0]),
                    "temperature_K": float(x[0, t, 1]),
                    "signed_peak_mm_h": linear[t],
                    "clamped_peak_mm_h": archive[t],
                    "max_signed_312h_mm_h": linear[t - 192 :].max(),
                    "median_divide_peak_mm_h": np.median(d["local"][:, t]),
                    "sum_120h_mm": archive[t:].sum(),
                }
            )
    write("headwater", rows)


@torch.no_grad()
def pulses(net, x, dx=500, factor=1.0):
    i = net.divide_ids.index(DIVIDE)
    assert i not in net.downstream and not x[i].any()
    with np.load(OUT / f"gradient_{GAUGE}_peak.npz") as d:
        assert not d["grad"][i].any() and not d["grad995"][i].any()
        obs = d["observed"]
        saved = d["q" if factor == 1 else "q995"]
    ch = SaintVenant(net, cell_length_m=dx, proposal_factor=factor)
    state = SaintVenant(net, cell_length_m=dx)(x[:, :192]).state
    assert not state.depth[ch.reach == i].any()
    event = x[:, 192:]
    reference = ch(event, state)
    q0 = reference.discharge[ch.terminal].sum(0).numpy()
    if dx == 500:
        np.testing.assert_array_equal(q0, saved)
    initial_end = float(ch.storage(reference.state))
    rows = []
    for depth in (0.001, 0.01, 0.1, 1.0):
        change = depth * net.area_km2[i] / 3.6
        altered = event.clone()
        altered[i, 0] += change
        result = ch(altered, state)
        q = result.discharge[ch.terminal].sum(0).numpy()
        taps = (q - q0) / change
        storage = (float(ch.storage(result.state)) - initial_end) / (3600 * change)
        assert abs(taps.sum() + storage - 1) < 1e-6
        face = (result.discharge[i] - reference.discharge[i]).sum().item() / change
        tangent = None
        if dx == 500 and factor == 1 and depth >= 0.01:
            tangent = read_tangent(GAUGE, net.divide_ids, f"{depth:g}")[i] @ (q0 - obs)
        rows.append(
            {
                "gauge": GAUGE,
                "divide": DIVIDE,
                "grid_m": dx,
                "factor": factor,
                "reference_gain": tangent,
                "pulse_mm_h": depth,
                "pulse_m3s": change,
                "export_from_reach_120": face,
                "outlet_120": taps.sum(),
                "retained_120": storage,
                "max_tap_lag_h": int(taps.argmax()),
                "negative_mass": float(-np.minimum(taps, 0).sum()),
                "one_sided_gain": float(taps @ ((q + q0) * 0.5 - obs)),
            }
        )
        print(rows[-1], flush=True)
    write(
        "dry_pulse"
        if dx == 500 and factor == 1
        else ("dry_grid" if dx == 250 else "dry_margin"),
        rows,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    nets = sources()
    activity(nets)
    x, t, _ = storm(GAUGE, nets[GAUGE])
    head(nets[GAUGE], t)
    pulses(nets[GAUGE], x)
    pulses(nets[GAUGE], x, factor=TRAINING_CFL_FACTOR)
    pulses(nets[GAUGE], x, dx=250)
