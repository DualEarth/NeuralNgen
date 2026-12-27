"""Aggregate completed development runs with the frozen validation rule."""

import json

import numpy as np
import pandas as pd
from panels import HERE, OUT, PANELS

from neuralngen.distributed.diagnostics import validation_rank

KEYS = ["panel", "clock", "trial", "seed", "passes"]


def read(folder):
    meta = json.loads((folder / "config.json").read_text())
    source, probe = PANELS[meta["panel"]]
    assert list(source) == meta["source"] and list(probe) == meta["probe"]
    trial = folder.name.split("_")[2]
    n = meta["at"][-1]
    params = {
        "panel": meta["panel"],
        "clock": meta["clock"],
        "seed": meta["seed"],
        "trial": trial,
        "passes": n,
    }
    assert folder.name == "_".join(str(params[k]) for k in KEYS)
    data = pd.read_csv(folder / "screen.csv", dtype={"gauge": str})
    if not np.isfinite(data.nse).all():
        raise ValueError(f"Undefined skill for {folder.name}")
    np.testing.assert_array_equal(
        data.passed, (data.nse >= 0.5) & (data.bias.abs() <= 25)
    )
    updates = pd.read_csv(folder / "passes.csv")
    assert updates.pass_count.tolist() == list(range(1, n + 1))
    rows = []
    for epoch in meta["at"]:
        now = data[data.pass_count == epoch]
        counts = updates[updates.pass_count <= epoch]
        stats = {
            **params,
            "pass_count": epoch,
            "updates": int(counts.updates.sum()),
            "clipped": int(counts.clipped.sum()),
            "zero": int(counts.zero.sum()),
            "seconds": counts.seconds.sum(),
            "loss": counts.loss.iloc[-1],
        }
        for name, group in now.groupby("period"):
            assert tuple(group.gauge) == (probe if name == "probe" else source)
            stats.update(
                {
                    f"{name}_n": len(group),
                    f"{name}_passed": int(group.passed.sum()),
                    f"{name}_nse": group.nse.median(),
                    f"{name}_p25": group.nse.quantile(0.25),
                    f"{name}_abs": group.bias.abs().median(),
                    f"{name}_signed": group.bias.median(),
                    f"{name}_dry": int(group.dry_gt_01.sum()),
                    f"{name}_max_dry": group.max_dry.max(),
                    f"{name}_max_ratio": group.max_ratio.max(),
                    f"{name}_inactive": int(group.inactive.sum()),
                }
            )
        rows.append(stats)
    # Only use the original source gauges in the temporal selection comparison.
    winner = min(
        rows,
        key=lambda r: validation_rank(
            {
                "passed_gauges": r["future_passed"],
                "median_nse": r["future_nse"],
                "median_abs_bias_pct": r["future_abs"],
            }
        ),
    )["pass_count"]
    for row in rows:
        row["selected"] = row["pass_count"] == winner
    return pd.DataFrame(rows), data.assign(**params, selected=data.pass_count == winner)


def main():
    rows, details = zip(
        *(
            read(p.parent)
            for p in sorted(OUT.glob("*/done"))
            if "_year_" not in p.parent.name
        )
    )
    frame = pd.concat(rows, ignore_index=True)
    detail = pd.concat(details, ignore_index=True)
    frame.to_csv(HERE / "screen_summary.csv", index=False, float_format="%.10g")
    detail.to_csv(HERE / "screen_gauges.csv", index=False, float_format="%.10g")
    cols = KEYS + [
        "pass_count",
        "fit_passed",
        "fit_nse",
        "future_passed",
        "future_nse",
        "future_abs",
        "probe_passed",
        "probe_nse",
        "probe_abs",
        "future_dry",
    ]
    print(frame.loc[frame.selected, cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
