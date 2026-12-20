"""Run the actual embedded C++ Python adapter, when NGEN_EXE is supplied."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed.owp import OWPLSTM


def _feature(identifier, properties, shape, coordinates):
    return {
        "id": identifier,
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": shape, "coordinates": coordinates},
    }


@pytest.mark.skipif(
    not os.environ.get("NGEN_EXE"),
    reason="set NGEN_EXE to a Python-enabled ngen binary",
)
def test_native_confluence(tmp_path):
    from neuralngen.distributed.bmi import DEPTH, DISCHARGE, write_realization

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = OWPLSTM(
            [1, 280, 200, 20], [1, 4, 100, 10], 1.0, 0.4, hidden_size=7
        ).eval()
    path = model.export_owp(tmp_path / "model")
    times = pd.date_range("2012-02-28 17:00", periods=48, freq="h")
    x = np.random.default_rng(42).random((3, len(times), 2)) * [12, 20] + [0, 270]
    records = []
    cats = []
    for i, area in enumerate([10.0, 20.0, 15.0]):
        name = f"cat-{i + 1}"
        records.append(
            {
                "divide_id": name,
                "area_sqkm": area,
                "elev_mean": 100.0 + i * 80,
                "slope_mean": 15.0 + i * 3,
            }
        )
        cats.append(
            _feature(
                name,
                {"areasqkm": area, "toid": "nex-3" if i < 2 else "nex-4"},
                "MultiPolygon",
                [[[[i, 0], [i, 1], [i + 1, 1], [i, 0]]]],
            )
        )
    nexuses = [
        _feature(f"nex-{k}", {"toid": f"cat-{k}"}, "Point", [k - 1, 1]) for k in [3, 4]
    ]
    for filename, features in [("cat", cats), ("nex", nexuses)]:
        (tmp_path / f"{filename}.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features})
        )
    realization = write_realization(tmp_path, path, records, times, x)
    result = subprocess.run(
        [
            str(Path(os.environ["NGEN_EXE"]).resolve()),
            "cat.geojson",
            "all",
            "nex.geojson",
            "all",
            str(realization),
        ],
        cwd=tmp_path,
        timeout=90,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    assert "Unit conversion failure" not in result.stdout, result.stdout
    attrs = torch.tensor(
        [[r["elev_mean"], r["slope_mean"]] for r in records], dtype=torch.double
    )
    with torch.no_grad():
        expected = model(torch.from_numpy(x), attrs)[0].numpy()
    flows = []
    for i, record in enumerate(records):
        frame = pd.read_csv(tmp_path / "outputs" / f"{record['divide_id']}.csv")
        assert pd.DatetimeIndex(frame["Time"]).equals(times)
        q = expected[i] * record["area_sqkm"] / 3.6
        np.testing.assert_allclose(frame[DEPTH], expected[i] / 1000, atol=1e-9)
        np.testing.assert_allclose(frame[DISCHARGE], q, rtol=1e-6)
        flows.append(q)
    # Native nexus aggregates *lateral* flux from immediate catchments only.
    for k, q in [(3, flows[0] + flows[1]), (4, flows[2])]:
        frame = pd.read_csv(
            tmp_path / "outputs" / f"nex-{k}_output.csv",
            header=None,
            skipinitialspace=True,
        )
        np.testing.assert_allclose(frame[2], q, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(
    not os.environ.get("NGEN_SAMPLE") or not os.environ.get("NGEN_EXE"),
    reason="provide SQLite-enabled NGEN_EXE and NGEN_SAMPLE gauge_01073000 directory",
)
def test_geopackage_to_bmi_and_routed_prediction(tmp_path):
    """Real sample geography and weather, synthetic static attributes and weights."""
    from neuralngen.distributed.bmi import write_realization
    from neuralngen.distributed.data import load_domain
    from neuralngen.distributed.deployment import route_native
    from neuralngen.distributed.fabric import load_network
    from neuralngen.distributed.training import DistributedLSTM

    sample = Path(os.environ["NGEN_SAMPLE"]).resolve()
    fabric = sample / "gauge_01073000.gpkg"
    net = load_network(fabric)
    assert len(net) == 5
    attrs = pd.DataFrame(
        {
            "divide_id": net.divide_ids,
            "elev_mean": 180 + 25 * np.arange(5),
            "slope_mean": 20 + 2 * np.arange(5),
        }
    )
    attrs.to_csv(tmp_path / "static.csv", index=False)
    manifest = tmp_path / "case.json"
    manifest.write_text(
        json.dumps(
            {
                "fabric": str(fabric),
                "forcings": str(sample / "forcing.nc"),
                "attributes": "static.csv",
            }
        )
    )
    domain = load_domain(manifest)
    assert len(domain.times) == 720
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(204)
        model = OWPLSTM(
            [1.0, 280.0, 210.0, 20.0],
            [2.0, 4.0, 150.0, 10.0],
            0.12,
            0.08,
            hidden_size=10,
        ).eval()
    config = model.export_owp(tmp_path / "bundle")
    path = write_realization(
        tmp_path, config, domain.records(), domain.times, domain.forcing.numpy()
    )
    result = subprocess.run(
        [
            str(Path(os.environ["NGEN_EXE"]).resolve()),
            str(fabric),
            "all",
            str(fabric),
            "all",
            str(path),
        ],
        cwd=tmp_path,
        timeout=180,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    assert "Unit conversion failure" not in result.stdout, result.stdout
    with torch.no_grad():
        expected = DistributedLSTM(model, domain).eval()(domain.forcing)
    local, route = route_native(domain, tmp_path / "outputs")
    torch.testing.assert_close(
        local, expected.local_mm_h.double(), atol=1e-7, rtol=1e-6
    )
    torch.testing.assert_close(
        route.discharge, expected.discharge_m3s, atol=1e-6, rtol=1e-5
    )
    assert route.residual.abs().max() < 1e-7
