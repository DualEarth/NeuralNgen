"""Run the selected regional export in the unmodified OWP BMI and NextGen.

The source networks supply local weather, terrain and geometry. The default
check compares against the archived CSVs without updating the experiment.
See README.md for dependencies and the command to write fresh tables.
"""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml
from lstm import bmi_lstm

from neuralngen.distributed import bmi
from neuralngen.distributed.data import RoutingDomain, load_domain
from neuralngen.distributed.deployment import load_bmi_runoff
from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "runs/ngiab_regional_v1"
TIMES = pd.date_range("2018-09-01", periods=336, freq="h")
MODEL_DIGEST = "7990756585dfff530f5cbf0e441a5d5b0b4d5f3f202df774b2a86e770b32714f"
NATIVE = ("10244950", "02143040")
AUXILIARY = {
    "DLWRF_surface": (200.0, 400.0),
    "PRES_surface": (80000.0, 100000.0),
    "SPFH_2maboveground": (0.005, 0.015),
    "DSWRF_surface": (0.0, 500.0),
    "UGRD_10maboveground": (-3.0, 5.0),
    "VGRD_10maboveground": (3.0, -5.0),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cases():
    manifest = read_json(Path("/data/ngen/regional/manifest.json"))
    split = read_json(RUN.with_suffix(".split.json"))
    study = read_json(RUN / "study.json")
    best = read_json(RUN / "best.json")
    handoff = read_json(RUN / "handoff.json")
    model = OWPLSTM.from_owp(RUN / best["config"])
    if (
        list(manifest["train"]) != split["train"]
        or len(split["train"]) != 60
        or list(manifest["reserve"]) != split["holdout"]
        or len(split["holdout"]) != 20
        or not set(split["train"]).isdisjoint(split["holdout"])
        or not set(NATIVE).issubset(split["train"])
        or best["epoch"] != handoff["selected_epoch"]
        or handoff["pass_count"] != 14
        or model.digest().hex() != handoff["model_sha256"]
        or handoff["model_sha256"] != MODEL_DIGEST
        or model.fit_signature != study["fingerprint"]
        or [str(p.relative_to(RUN)) for p in model.source_files]
        != handoff["local_model_files"]
    ):
        raise ValueError("Unexpected fitted model or station inventory")
    return [
        (gauge, Path(case), basin["network"])
        for (gauge, case), basin in zip(
            manifest["train"].items(), study["basins"], strict=True
        )
    ]


def copy_export(directory):
    """Change only the destination run_dir in a temporary three-file copy."""
    handoff = read_json(RUN / "handoff.json")
    for name in handoff["local_model_files"]:
        dest = directory / Path(name).relative_to("epoch-003")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RUN / name, dest)
    config = directory / "config.yml"
    cfg = yaml.safe_load(config.read_text())
    cfg["run_dir"] = str(directory.resolve())
    config.write_text(yaml.safe_dump(cfg))
    if OWPLSTM.from_owp(config).digest().hex() != handoff["model_sha256"]:
        raise ValueError("Transfer changed model or scales")
    return config


def source(case, network):
    domain = load_domain(case)
    for field in ("divide_ids", "reach_ids", "area_km2", "downstream", "nexus_ids"):
        if list(getattr(domain.network, field)) != network[field]:
            raise ValueError(f"Fitted geometry changed at {case}")
    if not (domain.times[: len(TIMES)] == TIMES).all():
        raise ValueError(f"Incorrect UTC clock at {case}")
    return domain


def config_for_divide(record, config, path):
    path.write_text(
        yaml.safe_dump(
            {
                "basin_id": record["divide_id"],
                "train_cfg_file": [str(config)],
                "time_step": "1 hour",
                "initial_state": "zero",
                "verbose": 0,
                **{
                    key: record[key] for key in ("elev_mean", "slope_mean", "area_sqkm")
                },
            }
        )
    )


def max_difference(expected, actual):
    if (
        expected.shape != actual.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError("Inconsistent result shape or nonfinite output")
    return float(np.abs(expected - actual).max())


@torch.no_grad()
def compare_direct(job):
    gauge, case, network, config = job
    model = OWPLSTM.from_owp(config)
    domain = source(case, network)
    weather = domain.forcing[:, : len(TIMES)]
    ref, (hidden, cell) = model(weather, domain.attributes)
    rows = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "catchment.yml"
        for idx, record in enumerate(domain.records()):
            config_for_divide(record, config, path)
            driver = bmi_lstm.bmi_LSTM()
            driver.initialize(str(path))
            if len(driver.ensemble_members) != 1 or driver.get_time_step() != 3600:
                raise ValueError("Expected one hourly member")
            member = driver.ensemble_members[0]
            if list(member.input_names) != [
                "APCP_surface",
                "TMP_2maboveground",
                "elev_mean",
                "slope_mean",
            ]:
                raise ValueError("Unexpected model features")
            values = np.empty((len(TIMES), 2))
            for j, x in enumerate(weather[idx].numpy()):
                driver.set_value(bmi.PRECIPITATION, x[:1])
                driver.set_value(bmi.TEMPERATURE, x[1:])
                driver.update()
                values[j, 0] = 1000 * driver.get_value_ptr(bmi.DEPTH)[0]
                values[j, 1] = driver.get_value_ptr(bmi.DISCHARGE)[0]
            if driver.get_current_time() != 3600 * len(TIMES):
                raise ValueError("Incorrect BMI time")
            reference = ref[idx].double().numpy()
            rows.append(
                {
                    "gauge": gauge,
                    "divide_id": record["divide_id"],
                    "hours": len(TIMES),
                    "positive_hours": int((values[:, 0] > 0).sum()),
                    "max_abs_depth_mm": max_difference(reference, values[:, 0]),
                    "max_abs_flow_m3s": max_difference(
                        reference * record["area_sqkm"] / 3.6, values[:, 1]
                    ),
                    "max_abs_final_h": max_difference(
                        hidden[0, idx].numpy(), member.h_t[0, 0].numpy()
                    ),
                    "max_abs_final_c": max_difference(
                        cell[0, idx].numpy(), member.c_t[0, 0].numpy()
                    ),
                }
            )
            driver.finalize()
    print(gauge, len(rows), flush=True)
    return rows


def check_direct(cases, config):
    jobs = [(*case, config) for case in cases]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [row for part in pool.map(compare_direct, jobs) for row in part]
    direct = pd.DataFrame(rows)
    if direct.divide_id.nunique() != 2888 or len(direct) != 2888:
        raise ValueError("Expected all 2,888 source divides")
    print(direct.filter(regex="max_abs_").max(), flush=True)
    return direct


def check_installation():
    torch.set_num_threads(1)
    if (
        not Path(bmi_lstm.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["OWP_LSTM_ROOT"]).resolve())
    ):
        raise ValueError("Set PYTHONPATH to the OWP clone")


def native(directory, fabric, config, domain, auxiliary_index):
    """Use the same CSV weather and subset with both BMI implementations."""
    network = domain.network
    weather = domain.forcing[:, : len(TIMES)].numpy()
    realization = bmi.write_realization(
        directory, config, domain.records(), TIMES, weather
    )
    if auxiliary_index is not None:
        settings = read_json(realization)
        params = settings["global"]["formulations"][0]["params"]
        params.update(
            python_type="lstm.bmi_lstm.bmi_LSTM",
            model_type_name="bmi_lstm",
            init_config=str(directory / "bmi/{{id}}.yml"),
        )
        driver = bmi_lstm.bmi_LSTM()
        names = driver.get_input_var_names()
        inputs = {n: bmi_lstm.EXTERNAL_NAME_CROSSWALK[n] for n in names}
        if set(inputs.values()) != {*AUXILIARY, "APCP_surface", "TMP_2maboveground"}:
            raise ValueError("Unexpected OWP host forcing fields")
        params["variables_names_map"] = inputs
        realization.write_text(json.dumps(settings))
        for record in domain.records():
            name = record["divide_id"]
            config_for_divide(record, config, directory / "bmi" / f"{name}.yml")
            path = directory / "forcing" / f"{name}.csv"
            frame = pd.read_csv(path, float_precision="round_trip")
            for external, internal in inputs.items():
                if internal in AUXILIARY:
                    column = f"{internal}[{driver.get_var_units(external)}]"
                    frame[column] = AUXILIARY[internal][auxiliary_index]
            frame.to_csv(path, index=False)
    for i, name in enumerate(network.divide_ids):
        frame = pd.read_csv(
            directory / "forcing" / f"{name}.csv", float_precision="round_trip"
        )
        if not np.array_equal(frame.iloc[:, 1:3].to_numpy(), weather[i]):
            raise ValueError("Forcing changed during CSV export")
    command = [
        str(Path(os.environ["NGEN_EXE"]).resolve(strict=True)),
        str(fabric),
        ",".join(network.divide_ids),
        str(fabric),
        ",".join(dict.fromkeys(network.nexus_ids)),
        str(realization),
    ]
    proc = subprocess.run(
        command,
        check=False,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0 or "Unit conversion failure" in proc.stdout:
        raise RuntimeError(proc.stdout[-3500:])
    outputs = directory / "outputs"
    depth = load_bmi_runoff(RoutingDomain(network, TIMES), outputs).numpy()
    flow = np.stack(
        [
            pd.read_csv(outputs / f"{name}.csv", float_precision="round_trip")[
                bmi.DISCHARGE
            ].to_numpy()
            for name in network.divide_ids
        ]
    )
    return depth, flow


@torch.no_grad()
def check_native(cases, config):
    model = OWPLSTM.from_owp(config)
    rows = []
    for gauge, case, network in cases:
        if gauge not in NATIVE:
            continue
        domain = source(case, network)
        depth, _ = model(domain.forcing[:, : len(TIMES)], domain.attributes)
        ref = depth.double().numpy()
        flow = ref * np.array(domain.network.area_km2)[:, None] / 3.6
        with TemporaryDirectory() as name:
            work = Path(name)
            fabric = work / "network.gpkg"
            shutil.copyfile(case.parent / read_json(case)["fabric"], fabric)
            for host, aux in (("owp_a", 0), ("owp_b", 1), ("neuralngen", None)):
                depth, lateral = native(work / host, fabric, config, domain, aux)
                if aux == 0:
                    first = (depth.copy(), lateral.copy())
                if aux == 1 and (
                    not np.array_equal(first[0], depth)
                    or not np.array_equal(first[1], lateral)
                ):
                    raise ValueError("Unused inputs changed native OWP BMI values")
                rows.append(
                    {
                        "gauge": gauge,
                        "bmi": host,
                        "divides": len(domain.network),
                        "divide_hours": ref.size,
                        "max_abs_depth_mm": max_difference(ref, depth),
                        "max_abs_flow_m3s": max_difference(flow, lateral),
                    }
                )
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write new results in a new directory"
    )
    output = parser.parse_args().output
    if output is not None and output.exists():
        raise FileExistsError(output)
    check_installation()
    cases = load_cases()
    with TemporaryDirectory() as temporary:
        config = copy_export(Path(temporary))
        direct = check_direct(cases, config)
        host = check_native(cases, config)
    if output is not None:
        output.mkdir(parents=True)
    for name, data in [("direct.csv", direct), ("native.csv", host)]:
        if output is not None:
            data.to_csv(output / name, mode="x", index=False)
        else:
            expected = pd.read_csv(
                HERE / name, dtype={"gauge": str}, float_precision="round_trip"
            )
            pd.testing.assert_frame_equal(data, expected, check_exact=True)
            print(f"Matched {name} exactly")


if __name__ == "__main__":
    main()
