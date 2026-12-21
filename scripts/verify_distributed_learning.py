"""Check learning from routed gauges against an exact synthetic OWP teacher.

Two confluences supply 16 weeks of fitting data and four weeks of validation.
Score the next four weeks there and in an unseen five-reach network. All
networks start with two weeks of warm-up. The fit sees only routed observations.
Shared channel physics and dense gauges make this a controlled recovery test.
The scores cannot estimate field skill or establish unique LSTM weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.data import Domain, Gauge, Study
from neuralngen.distributed.fabric import CompoundSection, Network
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import SaintVenant
from neuralngen.distributed.training import (
    CHUNK_HOURS,
    DistributedLSTM,
    evaluate,
    train,
)
from neuralngen.utils.performance_measures import nse

TIMES = pd.date_range("2004-01-01", periods=26 * 168, freq="h")
TRAIN, VALID, TEST = 2 * 168, 18 * 168, 22 * 168

# Downstream index, local area km², elevation m, terrain grade m/km,
# length m, bed width m, hydraulic slope m/m. Each reach has one divide.
LAYOUT = {
    "a": [
        (2, 6, 900, 85, 2000, 4, 0.0018),
        (2, 8, 500, 15, 2500, 5, 0.0011),
        (-1, 7, 100, 15, 3000, 8, 0.0008),
    ],
    "b": [
        (2, 9, 900, 15, 3000, 6, 0.0012),
        (2, 7, 500, 85, 1500, 4, 0.0020),
        (-1, 8, 100, 85, 2500, 8, 0.0011),
    ],
    "transfer": [
        (3, 6, 740, 62, 2500, 4, 0.0014),
        (3, 7, 800, 31, 2000, 5, 0.0010),
        (4, 8, 600, 45, 3000, 5, 0.0016),
        (4, 6, 420, 70, 2000, 7, 0.0012),
        (-1, 8, 230, 28, 3000, 10, 0.0007),
    ],
}


@torch.no_grad()
def teacher():
    """Two nonlinear stores with 5 h and 20 h memory and terrain-sensitive gains."""
    model = OWPLSTM([0, 283, 500, 50], [40, 6, 400, 35], 0.0, 1.0, hidden_size=2).eval()
    for weight in model.parameters():
        weight.zero_()
    # Gate order is input, forget, candidate, output. Normalized input
    # order is rain, temperature, elevation, grade. Output gates stay at 1/2.
    w = model.network.lstm.weight_ih_l0
    b = model.network.lstm.bias_ih_l0
    b[:2] = torch.tensor([-1.40, -1.60])
    w[:2] = torch.tensor([[0, -0.22, 0, 0.48], [0, -0.12, 0.38, 0]])
    w[4:6, 0] = 1
    for i, tau in enumerate((5.0, 20.0)):
        f = np.exp(-1 / tau)
        b[2 + i] = float(np.log(f / (1 - f)))
        # Undo the 40 mm input scale and the constant 1/2 output gate.
        model.network.head.weight[0, i] = float(80 * (1 - f))
    return model


def weather(seed, elevations):
    """Moving regional storms plus independent pulses on each divide."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(TIMES))

    def storms():
        depth = rng.gamma(1.6, 1.3, len(t)) * (rng.uniform(size=len(t)) < 0.045)
        return np.convolve(depth, [0.25, 0.65, 1.0, 0.65, 0.25])[: len(t)]

    regional = storms()
    warm = (
        283 + 5 * np.sin(2 * np.pi * (t - 8) / 24) + 2.6 * np.sin(2 * np.pi * t / 175)
    )
    rows = []
    for j, elevation in enumerate(elevations):
        pulse = np.pad(regional, (j, 0))[: len(t)]
        rain = 0.42 * pulse + 0.72 * storms()
        temp = warm - 0.003 * (elevation - 500) + rng.normal(0, 0.7, len(t))
        rows.append(np.column_stack([rain, temp]))
    return torch.from_numpy(np.round(np.stack(rows), 4))


@torch.no_grad()
def local_runoff(model, domain):
    """Replay every antecedent hour, carrying recurrent state across windows."""
    state = None
    depths = []
    for block in domain.forcing.split(CHUNK_HOURS, dim=1):
        y, state = model(block, domain.attributes, state)
        depths.append(y.double())
    return torch.cat(depths, dim=1)


@torch.no_grad()
def make_case(name, reference):
    rows = LAYOUT[name]
    downstream, area, elevation, _, length, width, slope = zip(*rows)
    count = len(rows)
    offset = {"a": 100, "b": 200, "transfer": 300}[name]
    network = Network(
        divide_ids=tuple(f"cat-{offset + i}" for i in range(count)),
        downstream=downstream,
        area_km2=tuple(map(float, area)),
        length_m=tuple(map(float, length)),
        width_m=tuple(map(float, width)),
        slope=slope,
        manning_n=(0.04,) * count,
        reach_ids=tuple(f"wb-{offset + i}" for i in range(count)),
        nexus_ids=tuple(
            f"nex-{offset + d}" if d >= 0 else f"tnx-{offset}" for d in downstream
        ),
        section=CompoundSection(
            bankfull_depth_m=(1.25,) * count,
            top_width_m=tuple(w + 5.0 for w in width),
            floodplain_width_m=tuple(3.0 * (w + 5) for w in width),
            floodplain_n=(0.075,) * count,
        ),
    )
    attrs = torch.tensor([row[2:4] for row in rows], dtype=torch.double)
    domain = Domain(network, TIMES, weather(17473 + offset, elevation), attrs)
    truth = local_runoff(reference, domain)
    lateral = truth * torch.tensor(area, dtype=torch.double)[:, None] / 3.6
    observed = SaintVenant(network)(lateral).discharge
    if name == "transfer":
        observed[:, :TEST] = torch.nan
    areas = network.upstream_area_km2
    gauges = tuple(
        Gauge(key, (i,), areas[i]) for i, key in enumerate(network.reach_ids)
    )
    study = Study(
        domain,
        gauges,
        observed,
        slice(TRAIN, VALID),
        slice(VALID, TEST),
        slice(TEST, len(TIMES)),
    )
    return study, truth


def score(config, cases, directory):
    """Replay the selected export on CPU, scoring routed and hidden signals."""
    model = OWPLSTM.from_owp(config)
    gauges, divides = [], []
    for name, (study, truth) in cases.items():
        holdout = "spatial_and_temporal" if name == "transfer" else "temporal"
        system = DistributedLSTM(model, study.domain).eval()
        result = evaluate(system, study, period="test")
        gauges.append(result.metrics.assign(basin=name, holdout=holdout))
        observed = truth[:, study.test].numpy()
        predicted = local_runoff(model, study.domain)[:, study.test].numpy()
        for key, y, p in zip(study.domain.network.divide_ids, observed, predicted):
            divides.append(
                {
                    "basin": name,
                    "holdout": holdout,
                    "divide_id": key,
                    "hours": len(y),
                    "nse": nse(y, p),
                    "rmse_mm_h": np.sqrt(np.mean((p - y) ** 2)),
                    "target_mm": y.sum(),
                    "predicted_mm": p.sum(),
                    "volume_bias_pct": 100 * (p.sum() / y.sum() - 1),
                }
            )
    summary = []
    for level, table in (
        ("gauge", pd.concat(gauges)),
        ("divide", pd.DataFrame(divides)),
    ):
        if not np.isfinite(table.nse).all():
            raise FloatingPointError(f"Undefined test NSE in {level} scores")
        table.to_csv(directory / f"{level}s.csv", index=False)
        for label, group in table.groupby("holdout"):
            summary.append(
                {
                    "level": level,
                    "holdout": label,
                    "n": len(group),
                    "median_nse": group.nse.median(),
                    "min_nse": group.nse.min(),
                    "median_abs_volume_bias_pct": group.volume_bias_pct.abs().median(),
                }
            )
    report = pd.DataFrame(summary)
    report.to_csv(directory / "summary.csv", index=False)
    print(report.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    reference = teacher()
    print("Generating synthetic routed observations on CPU", flush=True)
    cases = {name: make_case(name, reference) for name in ("a", "b")}
    best = train(
        [study for study, _ in cases.values()],
        args.directory / "fit",
        device=args.device,
    )
    print(f"Testing {best} on fitted basins and an unseen network", flush=True)
    cases["transfer"] = make_case("transfer", reference)
    score(best, cases, args.directory)


if __name__ == "__main__":
    main()
