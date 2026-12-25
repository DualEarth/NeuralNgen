"""Run the February BMI verification in six separate NextGen processes.

Build NextGen with Python, UDUNITS and SQLite as in docs/distributed.md.
The embedded interpreter must import NeuralNgen, bmipy and PyTorch. Set
NGEN_EXE to the executable and, if it uses a separate Python installation,
NGEN_PYTHONHOME to the embedded interpreter's prefix. Run from the repository
root with PYTHONPATH=src python manuscript/verify_native.py.

The C++ engine advances catchment BMIs. The external CPU solver replays
their CSV outputs. The two components save and restore separate checkpoints.
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from verify_bmi import HERE, RUN, SPLIT, TIMES, Simulation, compare, direct, replay

from neuralngen.distributed import bmi
from neuralngen.distributed.data import RoutingDomain, load_domain
from neuralngen.distributed.deployment import replay_native
from neuralngen.distributed.owp import OWPLSTM


def engine_environment():
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # The engine's working directory is a temporary realization directory.
    paths = [str(HERE.parent / "src")]
    paths.extend(
        str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p
    )
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if env.get("NGEN_PYTHONHOME"):
        env["PYTHONHOME"] = env["NGEN_PYTHONHOME"]
        env["PATH"] = str(Path(env["PYTHONHOME"]) / "bin") + os.pathsep + env["PATH"]
        env.pop("VIRTUAL_ENV", None)
    return env


def launch(executable, fabric, domain, config, forcing, start, stop):
    """Run a fresh C++ host, then reconstruct each hour from divide files."""
    work = fabric.parent
    root = work / f"native-{start}-{stop}"
    network = domain.network
    times = TIMES[start:stop]
    inputs = forcing[:, start:stop].numpy()
    realization = bmi.write_realization(root, config, domain.records(), times, inputs)
    for name, original in zip(network.divide_ids, inputs):
        frame = pd.read_csv(
            root / "forcing" / f"{name}.csv", float_precision="round_trip"
        )
        if not np.array_equal(pd.to_datetime(frame.Time).to_numpy(), times.to_numpy()):
            raise ValueError(f"Forcing timestamps changed on export for {name}")
        if not np.array_equal(frame.iloc[:, 1:].to_numpy(), original):
            raise ValueError(f"Forcing values changed on export for {name}")

    checkpoint = work / "catchments.ckpt"
    channel = work / "channels.bin"
    if start or stop == SPLIT:
        protocol = (
            {"restore": {"step": "latest", "fatal": True}}
            if start
            else {"save": {"frequency": -1, "fatal": True}}
        )
        spec = json.loads(realization.read_text())
        spec["serialization"] = {"path": str(checkpoint), **protocol}
        realization.write_text(json.dumps(spec))

    command = [
        str(executable),
        str(fabric),
        ",".join(network.divide_ids),
        str(fabric),
        ",".join(dict.fromkeys(network.nexus_ids)),
        str(realization),
    ]
    result = subprocess.run(
        command,
        check=False,
        cwd=root,
        env=engine_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=900,
    )
    if result.returncode or "Unit conversion failure" in result.stdout:
        raise RuntimeError(f"NextGen failed at hour {start}\n{result.stdout[-4000:]}")
    if stop == SPLIT and checkpoint.stat().st_size == 0:
        raise RuntimeError("Empty NextGen checkpoint")

    (block,) = replay_native(
        RoutingDomain(network, times),
        root / "outputs",
        hours_per_chunk=len(times),
        resume=channel if start else None,
    )
    if stop == SPLIT:
        block.save(channel)
    lateral = np.stack(
        [
            pd.read_csv(root / "outputs" / f"{name}.csv", float_precision="round_trip")[
                bmi.DISCHARGE
            ].to_numpy()
            for name in network.divide_ids
        ]
    )
    return Simulation(
        block.local_mm_h.numpy(),
        lateral,
        block.result.discharge.numpy(),
        block.result.residual.numpy(),
    )


def verify(basin, case, metadata, config, model, executable):
    domain = load_domain(case)
    net = domain.network
    for key in ("divide_ids", "reach_ids", "nexus_ids", "downstream", "area_km2"):
        if list(getattr(net, key)) != metadata["network"][key]:
            raise ValueError(f"Joint fit and case disagree on {key} for {basin}")
    indices = domain.times.get_indexer(TIMES)
    if (indices < 0).any():
        raise ValueError(f"Incomplete storm interval for {basin}")
    forcing = domain.forcing[:, indices]
    batched = direct(model, domain, forcing)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Keep the GeoPackage reader and any temporary files away from raw data.
        source = case.parent / json.loads(case.read_text())["fabric"]
        fabric = Path(shutil.copyfile(source, work / "network.gpkg"))
        whole = launch(executable, fabric, domain, config, forcing, 0, len(TIMES))
        first = launch(executable, fabric, domain, config, forcing, 0, SPLIT)
        last = launch(executable, fabric, domain, config, forcing, SPLIT, len(TIMES))
        python = replay(work, config, domain, forcing, 0, len(TIMES))
    split = Simulation(*(np.concatenate(parts, axis=-1) for parts in zip(first, last)))
    for run in (batched, python, whole, split):
        if not all(np.isfinite(field).all() for field in run):
            raise FloatingPointError(f"Nonfinite results in {basin}")
    return [
        compare(basin, net, batched, whole, "native_vs_direct"),
        compare(basin, net, python, whole, "native_vs_python_bmi"),
        compare(basin, net, whole, split, "restart_vs_native"),
        compare(basin, net, batched, split, "restart_vs_direct"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngen", type=Path, default=os.environ.get("NGEN_EXE"))
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--output", type=Path, default=HERE / "data" / "native.csv")
    args = parser.parse_args()
    if not args.ngen:
        parser.error("Set NGEN_EXE or supply --ngen")
    executable = args.ngen.resolve(strict=True)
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
        case = args.data / basin / "inputs" / "case.json"
        records.extend(verify(basin, case, metadata, config, model, executable))
    result = pd.concat(records, ignore_index=True)
    result["epoch"] = best["epoch"]
    result["model_sha256"] = model.digest().hex()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False)
    numeric = result.filter(regex="^max_abs_")
    print(numeric.groupby([result.basin, result.comparison]).max().to_string())


if __name__ == "__main__":
    main()
