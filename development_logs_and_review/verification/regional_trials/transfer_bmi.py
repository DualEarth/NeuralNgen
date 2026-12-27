"""Check a relocated inference-only export using the independent OWP BMI."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from hourly_bmi import run_bmi
from lstm import bmi_lstm
from owp_diagnostics import transfer_check
from ruamel.yaml import YAML

from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "runs"


def check(name, config, expected=None):
    config = config.resolve()
    original = OWPLSTM.from_owp(config).requires_grad_(False)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "moved"
        for source in original.source_files:
            dest = root / source.relative_to(config.parent)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        moved = root / "config.yml"
        yaml = YAML(typ="safe", pure=True)
        yaml.version = (1, 1)
        record = yaml.load(moved)
        record["run_dir"] = str(root)
        yaml.dump(record, moved)
        assert OWPLSTM.from_owp(moved).digest() == original.digest()
        reference = transfer_check(original)
        if expected is not None:
            pd.testing.assert_frame_equal(
                reference,
                pd.read_csv(expected, float_precision="round_trip"),
                check_exact=True,
            )
        for site, x in reference.groupby("site"):
            area = x.area_km2.iloc[0]
            a = torch.from_numpy(x[["elev_mean", "slope_mean"]].to_numpy()[0])
            forcing = torch.from_numpy(
                x[["APCP_surface", "TMP_2maboveground"]].to_numpy()
            )
            q, _ = run_bmi(tmp, moved, area, a, forcing, {168, 336})
            reset, _ = run_bmi(tmp, moved, area, a, forcing[168:].clone(), {168})
            impact = np.abs(q[168:] - reset)
            delta = q - x.local_runoff_mm_h.to_numpy()
            np.testing.assert_allclose(q, x.local_runoff_mm_h, rtol=2e-4, atol=5e-5)
            np.testing.assert_allclose(
                q * area / 3.6, x.lateral_m3_s, rtol=2e-4, atol=5e-5 * area / 3.6
            )
            yield {
                "model": name,
                "site": site,
                "hours": len(q),
                "nonzero": (q > 0).sum(),
                "volume_mm": q.sum(),
                "max_mm_h": np.abs(delta).max(),
                "rms_mm_h": np.sqrt(np.mean(delta**2)),
                "reset_max_mm_h": impact.max(),
                "reset_detected_hours": (impact > 5e-5 + 2e-4 * np.abs(q[168:])).sum(),
                "digest": original.digest().hex(),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(1)
    assert (
        Path(os.environ["OWP_LSTM_ROOT"]).resolve()
        in Path(bmi_lstm.__file__).resolve().parents
    )
    if opts.original:
        trial = "original"
        path = RUN / "owp_snow_distributed_v10"
        rows = [
            r
            for e, n in enumerate([72, 144, 162], 1)
            for r in check(n, path / f"epoch-{e:03d}/config.yml")
        ]
    else:
        trial = "pilot"
        path = RUN / "regional_v11/trials/production_pilot"
        decision = json.loads((path / "handoff.json").read_text())
        config = path / json.loads((path / "best.json").read_text())["config"]
        rows = list(
            check(
                decision["pass_count"], config, path / decision["parity_check"]["file"]
            )
        )
        assert all(row["digest"] == decision["model_sha256"] for row in rows)
    df = pd.DataFrame(rows)
    print(df.drop(columns="digest").to_string(index=False))
    df.to_csv(HERE / f"transfer_bmi_{trial}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
