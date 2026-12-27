"""Passively tag modeled lateral volume and compare it with discharge sensitivity.

The tag uses complete donor-cell mixing and accepted signed hydraulic exchanges.
It affects neither the hydrodynamic state nor the choice of time step.
"""

import argparse
import csv
import time

import torch
from events import GAUGES, HERE, OUT, Recorder, SaintVenant, sources, storm


def ranks(net):
    """Remaining reach ends from each reach through the outlet, inclusive."""
    rank = torch.ones(len(net), dtype=torch.long)
    for i in reversed(range(len(net))):
        j = net.downstream[i]
        if j != -1:
            rank[i] += rank[j]
    return rank


class Tagged(Recorder):
    def __init__(self, net, **kwargs):
        super().__init__(net, **kwargs)
        self.order = ranks(net)[self.reach]
        self.cell = torch.arange(len(self.dx))
        self.tag = self.dx.new_zeros((len(self.dx), int(self.order.max()) + 1))
        self.accounted = self.tag.new_zeros(self.tag.shape[1])
        self.inject = True
        self.candidate = None

    def _step(self, h, u, source, dt):
        output = super()._step(h, u, source, dt)
        self.candidate = (h, source, dt, output[2])
        return output

    def _rate(self, h, u):
        count = len(self.durations)
        rate = super()._rate(h, u)
        if len(self.durations) > count:
            self.transport_tag(*self.candidate)
        self.candidate = None
        return rate

    def transport_tag(self, h, source, dt, flux):
        # A reverse flux sees the downstream cell as its donor.
        donor = torch.where(flux >= 0, self.cell, self.neighbour)
        target = torch.where(flux >= 0, self.neighbour, self.cell)
        water = self.area(h) * self.dx
        fraction = (dt * flux.abs() / water[donor].clamp_min(1e-24)).unsqueeze(1)
        transfer = fraction * self.tag[donor]
        self.tag.index_add_(0, donor, -transfer)
        self.accounted += transfer[self.outlet].sum(dim=0)
        transfer[self.outlet] = 0
        self.tag.index_add_(0, target, transfer)
        if self.inject:
            self.tag[self.cell, self.order] += source * dt

    def check(self, state, total):
        assert self.tag.min() >= -1e-8
        excess = self.tag.sum(1) - self.area(state.depth) * self.dx
        assert excess.max() < 1e-7
        err = float(self.tag.sum() + self.accounted.sum()) - total
        assert abs(err) < 1e-5
        return err

    def progress(self, count):
        # Net number of crossings, with one counted for the terminal boundary.
        orders = torch.arange(self.tag.shape[1])
        progress = orders[None, :] - self.order[:, None]
        return float(
            self.tag[progress >= count].sum() + self.accounted[orders >= count].sum()
        )

    def follow(self):
        self.inject = False
        self.accounted = self.accounted.sum().reshape(1)
        self.tag = self.tag.sum(dim=1, keepdim=True)


@torch.no_grad()
def trace(net, pulse, state, dx):
    ch = Tagged(net, cell_length_m=dx)
    total = float(pulse[:, 0].sum()) * 3600
    tagged = ch(pulse[:, :1], state)
    first = float(ch.accounted.sum())
    data = {
        "steps": tagged.steps,
        "input_m3": total,
        "one_face_pct": 100 * ch.progress(1) / total,
        "two_faces_pct": 100 * ch.progress(2) / total,
        "three_faces_pct": 100 * ch.progress(3) / total,
        "four_faces_pct": 100 * ch.progress(4) / total,
        "tag_exit1_pct": 100 * first / total,
        "tag_exit1_multiple_pct": 100 * float(ch.accounted[2:].sum()) / total,
    }
    assert data["one_face_pct"] >= data["two_faces_pct"] >= data["three_faces_pct"]
    errors = [abs(ch.check(tagged.state, total))]
    ch.follow()
    state = tagged.state
    start = 1
    for stop in [6, 12, 24, 48, 72, 120]:
        state = ch(pulse[:, start:stop], state).state
        errors.append(abs(ch.check(state, total)))
        data[f"tag_exit{stop}_pct"] = 100 * float(ch.accounted.sum()) / total
        start = stop
    data["max_tag_error_m3"] = max(errors)
    return data, tagged


def trace_event(net, g, dx):
    x, _, times = storm(g, net)
    ch = SaintVenant(net, cell_length_m=dx)
    warm = ch(x[:, :192]).state
    pulse = x[:, 192:]
    data, tagged = trace(net, pulse, warm, dx)
    # Independent hydraulic pass and one-hour sensitivity on its accepted clock.
    y = pulse[:, :1].clone().requires_grad_()
    reference = ch(y, warm)
    for lhs, rhs in zip(
        (*tagged.state, tagged.discharge), (*reference.state, reference.discharge)
    ):
        torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
    (grad,) = torch.autograd.grad(reference.discharge[ch.terminal].sum(), y)
    weighted = grad[:, 0] * pulse[:, 0] / pulse[:, 0].sum()
    multiple = ranks(net) >= 2

    # Central difference repeats adaptive clock decisions with perturbed forcing.
    def f(scale):
        return ch(scale * pulse[:, :1], warm).discharge[ch.terminal].sum()

    eps = 0.001
    fd = (f(1 + eps) - f(1 - eps)) / (2 * eps * pulse[:, 0].sum())
    return dict(
        gauge=g,
        grid_m=dx,
        utc=str(times[192])[:19],
        **data,
        signal_exit1_pct=100 * float(weighted.sum()),
        signal_exit1_multiple_pct=100 * float(weighted[multiple].sum()),
        adaptive_fd_pct=100 * float(fd),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs="+", type=int, default=[500, 250])
    parser.add_argument("--gauge", nargs="+", default=GAUGES)
    args = parser.parse_args()
    nets = sources()
    rows = []
    for dx in args.grid:
        for g in args.gauge:
            cache = OUT / f"{g}_tracer_{dx}.csv"
            if cache.exists():
                with cache.open() as fh:
                    (row,) = csv.DictReader(fh)
            else:
                row = trace_event(nets[g], g, dx)
                with cache.open("w") as fh:
                    wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=row)
                    wr.writeheader()
                    wr.writerow(row)
            rows.append(row)
            print(time.strftime("%H:%M:%S", time.gmtime()), row, flush=True)
    with (HERE / "tracer.csv").open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
