"""Audit the effect of parameter requires_grad under no_grad, and exact exports."""

import numpy as np
import pandas as pd
import torch
from diagnose import CHECKS, HERE, SCRATCH, VERSION
from replay import model_for


def main():
    committed = torch.load(VERSION / "latest.pt", map_location="cpu", weights_only=True)
    for e, key in ((1, "best_model"), (3, "model")):
        m = model_for(e)
        for k, v in m.state_dict().items():
            assert v.equal(committed[key][k])
    totals = pd.read_csv(
        VERSION / "epoch-001/validation_divides.csv", float_precision="round_trip"
    ).set_index("divide_id")
    rows = []
    for e, n in CHECKS.items():
        for path in sorted((SCRATCH / f"e{e}").glob("*_reference.npz")):
            with np.load(path) as ref, np.load(
                path.with_name(path.name.replace("reference", "local"))
            ) as deployment:
                assert ref["digest"] == deployment["digest"]
                assert ref["signature"] == deployment["signature"]
                diff = (ref["local"] - deployment["local"]).astype(float)
                row = {
                    "gauge": ref["gauge"].item(),
                    "pass_count": n,
                    "divides": len(diff),
                    "max_hourly_mm_h": abs(diff).max(),
                    "rms_mm_h": np.sqrt((diff**2).mean()),
                    "max_direct_m3s": abs(ref["direct"] - deployment["direct"]).max(),
                }
                if e == 1:
                    archived = totals.loc[ref["divide"], "local_runoff_mm"].to_numpy()
                    for k, d in [("ref", ref), ("deployment", deployment)]:
                        q = d["local"][:, 24816:].sum(1, dtype=float)
                        row[k + "_mm"] = abs(archived - q).max()
                        row[k + "_changed"] = int((archived != q).sum())
                rows.append(row)
    df = pd.DataFrame(rows)
    print(
        df.groupby("pass_count")[
            ["max_hourly_mm_h", "rms_mm_h", "max_direct_m3s", "ref_mm", "deployment_mm"]
        ]
        .max()
        .to_string()
    )
    assert len(df) == 123 and df.ref_changed.sum() == 0
    df.to_csv(HERE / "precision.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
