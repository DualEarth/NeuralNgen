"""Compare propagation speed with a right-going linear shallow-water wave."""

import csv
import math
from types import SimpleNamespace

import torch
from events import HERE, Recorder, time_summary

from neuralngen.distributed.routing import ChannelState


@torch.no_grad()
def linear(dx, reaches):
    length, duration = 80000.0, 5400.0
    depth, amplitude, center, width = 1.2, 1e-5, 16000.0, 2400.0
    channel = SimpleNamespace(
        downstream=tuple(range(1, reaches)) + (-1,),
        length_m=[length / reaches] * reaches,
        width_m=[8.0] * reaches,
        slope=[0.0] * reaches,
        manning_n=[1e-8] * reaches,
    )
    ch = Recorder(channel, cell_length_m=dx)
    assert (ch.dx == dx).all()
    c = math.sqrt(ch.gravity * depth)
    edge = ch.dx.cumsum(0)
    position = edge - dx / 2

    def exact_elevation(origin):
        def integral(x):
            return 0.5 * math.sqrt(math.pi) * width * torch.erf((x - origin) / width)

        return amplitude * (integral(edge) - integral(edge - dx)) / dx

    initial = depth + exact_elevation(center)
    velocity = (amplitude * c / depth) * torch.exp(-((edge - center) / width).square())
    state = ChannelState(initial, velocity)
    moved = ch(torch.zeros((reaches, 1), dtype=torch.double), state, seconds=duration)
    actual = moved.state.depth - depth
    reference = exact_elevation(center + c * duration)
    displacement = float(actual @ position / actual.sum()) - center
    return {
        "grid_m": dx,
        "reaches": reaches,
        "speed_reference_m_s": c,
        "speed_estimate_m_s": displacement / duration,
        "centroid_error_m": displacement - c * duration,
        "l1_pct": 100 * float((actual - reference).abs().sum() / reference.sum()),
        "amplitude_error_pct": 100 * float(actual.max() / reference.max() - 1),
        **time_summary(ch, moved, duration / 3600),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [linear(dx, n) for n in (1, 40) for dx in (500, 250, 125, 62.5, 31.25)]
    with (HERE / "wave.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
