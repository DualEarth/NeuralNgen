"""Verify opposing divide-level loss derivatives with isolated actual pulses."""

import argparse
import csv
import time

import numpy as np
import torch
from events import HERE, OUT, SaintVenant, sources, storm

# Five source events with both signs and complete 120-hour observations.
GAUGES = ("03455500", "11176400", "02472000", "03346000", "04197100")


@torch.no_grad()
def evaluate(g, net):
    path = OUT / f"credit_{g}.csv"
    if path.exists():
        return
    with np.load(OUT / f"gradient_{g}_peak.npz") as d:
        np.testing.assert_array_equal(d["divide"], net.divide_ids)
        obs, gradient, timing = d["observed"], d["grad"][:, 0], d["time"]
        accelerated = d["grad995"][:, 0]
    x, _, times = storm(g, net)
    np.testing.assert_array_equal(timing, times[192:])
    ch = SaintVenant(net)
    state = ch(x[:, :192]).state
    pulse = x[:, 192:]
    influence = gradient * pulse[:, 0].numpy()
    assert influence.min() < 0 < influence.max()

    def routed(i, change):
        forcing = pulse.clone()
        forcing[i, 0] += change
        q = ch(forcing, state)
        return q.discharge[ch.terminal].sum(0).numpy()

    rows = []
    for i in (int(influence.argmin()), int(influence.argmax())):
        for fraction in (0.01, 0.05):
            delta = float(pulse[i, 0]) * fraction

            plus, minus = routed(i, delta), routed(i, -delta)
            direction = np.dot(0.5 * (plus + minus) - obs, plus - minus) / (2 * delta)
            rows.append(
                {
                    "gauge": g,
                    "divide": net.divide_ids[i],
                    "utc": str(times[192])[:19],
                    "pulse_m3s": float(pulse[i, 0]),
                    "pct": 100 * fraction,
                    "adjoint": gradient[i],
                    "adjoint995": accelerated[i],
                    "adaptive_difference": direction,
                    "error_pct": 100 * (direction / gradient[i] - 1),
                }
            )
    with path.open("w") as fh:
        wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print(time.strftime("%H:%M:%S", time.gmtime()), g, "done", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", nargs="+", default=GAUGES)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    nets = sources()
    rows = []
    for g in args.gauge:
        if args.collect:
            with (OUT / f"credit_{g}.csv").open() as fh:
                rows.extend(csv.DictReader(fh))
        else:
            evaluate(g, nets[g])
    if args.collect:
        with (HERE / "local_credit.csv").open("w") as fh:
            wr = csv.DictWriter(fh, lineterminator="\n", fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
