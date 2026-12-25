"""Replay the joint OWP fit through the public Python BMI and channel checkpoints.

Run with PYTHONPATH=src in the distributed CPU environment with bmipy installed.
The Python host provides the hourly exchange and writes the catchment CSVs.
The three runs start with zero recurrent state and dry channels on February 1.
Errors measure agreement between implementations on the same weather inputs.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed import bmi
from neuralngen.distributed.data import RoutingDomain, load_domain
from neuralngen.distributed.deployment import replay_native
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import DistributedLSTM

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs" / "carmel_arroyo_seco"
TIMES = pd.date_range("2024-02-01", periods=168, freq="h")
SPLIT = 73


class Simulation(NamedTuple):
    local_mm_h: np.ndarray
    lateral_m3s: np.ndarray
    reach_m3s: np.ndarray
    balance_m3: np.ndarray


@torch.no_grad()
def direct(model, domain, forcing):
    """One forward call over the full basin and 168-hour sequence."""
    system = DistributedLSTM(model, domain).eval()
    result = system(forcing)
    depth = result.local_mm_h.double().numpy()
    lateral = depth * (system.area.numpy()[:, None] / 3.6)
    return Simulation(
        depth, lateral, result.discharge_m3s.numpy(), result.residual_m3.numpy()
    )


def save_state(driver, path):
    driver.set_value("ngen::serialization_create", np.array([1], dtype=np.int32))
    size = driver.get_value("ngen::serialization_size", np.empty(1, dtype=np.int64))
    payload = driver.get_value("ngen::serialization_state", np.empty(size[0], np.uint8))
    path.write_bytes(payload.tobytes())
    driver.set_value("ngen::serialization_free", np.array([1], dtype=np.int32))


def run_divide(root, name, times, expected, offset, save):
    """Exchange each hour through BMI, using generated inputs and a fresh instance."""
    state = root.parent / f"{name}.bin"
    driver = bmi.CatchmentBMI()
    driver.initialize(str(root / "bmi" / f"{name}.json"))
    try:
        if offset:
            data = np.frombuffer(state.read_bytes(), dtype=np.uint8)
            size = np.array([data.size], np.int64)
            driver.set_value("ngen::serialization_size", size)
            driver.set_value("ngen::serialization_state", data)
        if driver.get_current_time() != offset * 3600:
            raise ValueError(f"Incorrect initial model clock at {name}")
        weather = pd.read_csv(
            root / "forcing" / f"{name}.csv", float_precision="round_trip"
        )
        if not (pd.to_datetime(weather.Time).to_numpy() == times.to_numpy()).all():
            raise ValueError(f"Incorrect forcing clock at {name}")
        if not np.array_equal(weather.iloc[:, 1:].to_numpy(), expected):
            raise ValueError(f"Forcing export differs from original inputs for {name}")
        lateral = np.empty(len(times))
        scalar = np.empty(1)
        with (root / "outputs" / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Time Step", "Time", bmi.DEPTH, bmi.DISCHARGE])
            for i, (stamp, rain, temp) in enumerate(weather.itertuples(index=False)):
                driver.set_value(bmi.PRECIPITATION, [rain])
                driver.set_value(bmi.TEMPERATURE, [temp])
                driver.update()
                depth = driver.get_value(bmi.DEPTH, scalar).item()
                lateral[i] = driver.get_value(bmi.DISCHARGE, scalar).item()
                writer.writerow([i, stamp, depth, float(lateral[i])])
        if driver.get_current_time() != driver.get_end_time():
            raise ValueError(f"Incomplete model clock at {name}")
        if save:
            save_state(driver, state)
        return lateral
    finally:
        driver.finalize()


def replay(work, config, domain, forcing, start, stop):
    """Run one independent realization and replay its checked local depths."""
    times = TIMES[start:stop]
    root = work / f"hours-{start}-{stop}"
    inputs = forcing[:, start:stop].numpy()
    bmi.write_realization(root, config, domain.records(), times, inputs)
    save = stop == SPLIT
    lateral = np.stack(
        [
            run_divide(root, name, times, inputs[i], start, save)
            for i, name in enumerate(domain.network.divide_ids)
        ]
    )
    checkpoint = work / "channels.bin"
    (block,) = replay_native(
        RoutingDomain(domain.network, times),
        root / "outputs",
        hours_per_chunk=len(times),
        resume=checkpoint if start else None,
    )
    if save:
        block.save(checkpoint)
    return Simulation(
        block.local_mm_h.numpy(),
        lateral,
        block.result.discharge.numpy(),
        block.result.residual.numpy(),
    )


def compare(basin, network, reference, candidate, label):
    """Each reach row reports its temporal maxima and the basin outlet comparison."""
    terminal = np.asarray(network.downstream) == -1
    q_ref = reference.reach_m3s[terminal].sum(axis=0)
    q_test = candidate.reach_m3s[terminal].sum(axis=0)
    local, lateral, reach = (
        abs(actual - expected).max(axis=1)
        for actual, expected in zip(candidate[:3], reference[:3])
    )
    return pd.DataFrame(
        {
            "basin": basin,
            "comparison": label,
            "start_utc": TIMES[0].isoformat() + "Z",
            "hours": len(TIMES),
            "split_after_h": SPLIT,
            "divides": len(network),
            "divide_id": network.divide_ids,
            "reach_id": network.reach_ids,
            "terminal": terminal,
            "max_abs_local_mm_h": local,
            "max_abs_lateral_m3s": lateral,
            "max_abs_reach_m3s": reach,
            "max_abs_outlet_m3s": abs(q_test - q_ref).max(),
            "reference_peak_outlet_m3s": q_ref.max(),
            "candidate_peak_outlet_m3s": q_test.max(),
            "reference_max_abs_balance_m3": abs(reference.balance_m3).max(),
            "candidate_max_abs_balance_m3": abs(candidate.balance_m3).max(),
        }
    )


def verify(basin, data, config, model, network):
    domain = load_domain(data / basin / "inputs" / "case.json")
    for field in ("divide_ids", "reach_ids", "nexus_ids", "downstream", "area_km2"):
        if list(getattr(domain.network, field)) != network[field]:
            raise ValueError(f"Case {basin} differs from joint fit in {field}")
    index = domain.times.get_indexer(TIMES)
    if (index < 0).any():
        raise ValueError(f"Incomplete storm interval for {basin}")
    forcing = domain.forcing[:, index]
    batched = direct(model, domain, forcing)
    with TemporaryDirectory() as folder:
        work = Path(folder)
        whole = replay(work, config, domain, forcing, 0, len(TIMES))
        first = replay(work, config, domain, forcing, 0, SPLIT)
        last = replay(work, config, domain, forcing, SPLIT, len(TIMES))
    split = Simulation(*(np.concatenate(parts, axis=-1) for parts in zip(first, last)))
    for run in (batched, whole, split):
        if not all(np.isfinite(field).all() for field in run):
            raise FloatingPointError(f"Nonfinite results in {basin}")
    return [
        compare(basin, domain.network, batched, whole, "bmi_vs_direct"),
        compare(basin, domain.network, whole, split, "restart_vs_bmi"),
        compare(basin, domain.network, batched, split, "restart_vs_direct"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--output", type=Path, default=HERE / "data" / "bmi.csv")
    args = parser.parse_args()
    torch.set_num_threads(1)
    best = json.loads((RUN / "best.json").read_text())
    source = json.loads((RUN / "study.json").read_text())
    config = RUN / best["config"]
    model = OWPLSTM.from_owp(config).requires_grad_(False)
    if (
        best["epoch"] != 9
        or best["config"] != "epoch-009/config.yml"
        or model.fit_signature != source["fingerprint"]
        or len(source["basins"]) != 2
    ):
        raise ValueError("Expected the selected epoch 9 of the joint regional fit")
    records = []
    for basin, metadata in zip(("carmel", "arroyo_seco"), source["basins"]):
        records.extend(verify(basin, args.data, config, model, metadata["network"]))
    results = pd.concat(records, ignore_index=True)
    results["epoch"] = best["epoch"]
    results["model_sha256"] = model.digest().hex()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results.to_csv(args.output, index=False)
    numeric = results.filter(regex="^max_abs_")
    print(numeric.groupby([results.basin, results.comparison]).max().to_string())


if __name__ == "__main__":
    main()
