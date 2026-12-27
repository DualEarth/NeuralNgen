"""Recompute stress-test scores and separate excess volume in dry hours."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "runs/fit_dynamics"


def evaluate(case, tag):
    reference = RUNS / f"{case}_confirm"
    model = RUNS / f"{case}_{tag}"
    final = model / "refined"
    scores = pd.read_csv(final / "scores.csv", dtype={"gauge": str})
    if scores.model.nunique() != 1 or scores.gauge.duplicated().any():
        raise ValueError("Each trial must use a single shared model at distinct gauges")
    history = pd.read_csv(
        model / ("refinement.csv" if tag == "confirm" else "history.csv")
    )
    passes = len(history)
    if passes != (36 if tag == "36" else 18):
        raise ValueError(f"Incomplete training in {model}")
    replay = scores.groupby("panel").replay_seconds.first().sum()
    for panel, group in scores.groupby("panel"):
        with np.load(final / f"{panel}.npz") as check, np.load(
            reference / "runoff" / f"{panel}.npz"
        ) as warm:
            for key in ("time", "gauge", "divide", "y"):
                np.testing.assert_array_equal(warm[key], check[key])
            np.testing.assert_array_equal(check["gauge"], group.gauge)
            if (check["local"] < 0).any() or not np.isfinite(check["local"]).all():
                raise ValueError(f"Invalid divide runoff in {model}")
            y, q = check["y"], check["q"]
            if q.shape != y.shape or len(y) != len(group):
                raise ValueError(f"Misaligned gauge series in {model}")
            for (_, row), obs, sim in zip(group.iterrows(), y, q):
                valid = np.isfinite(obs)
                obs, sim = obs[valid], sim[valid]
                dry = obs == 0
                nse = 1 - ((obs - sim) ** 2).mean() / obs.var()
                bias = 100 * (sim.sum() - obs.sum()) / obs.sum()
                np.testing.assert_allclose(
                    [row.nse, row.volume_bias_pct], [nse, bias], atol=1e-9
                )
                if row.valid != len(obs) or row.passed != (
                    nse >= 0.5 and abs(bias) <= 25
                ):
                    raise ValueError(f"Mismatch for {row.gauge} in {model}")
                yield {
                    "run": case,
                    "seed": 902,
                    "panel": panel,
                    "passes": passes,
                    "zero_weight": 4 if tag == "zero" else 1,
                    "gauge": row.gauge,
                    "valid": len(obs),
                    "zero_hours": int(dry.sum()),
                    "observed_mm": obs.sum(),
                    "predicted_mm": sim.sum(),
                    "predicted_during_zero_mm": sim[dry].sum(),
                    "dry_sse": np.square(sim[dry]).sum(),
                    "wet_sse": np.square(sim[~dry] - obs[~dry]).sum(),
                    "nse": nse,
                    "volume_bias_pct": bias,
                    "passed": row.passed,
                    "refinement_s": history.seconds.sum(),
                    "replay_s": replay,
                    "model": row.model,
                }


if __name__ == "__main__":
    results = pd.DataFrame(
        row
        for case in ["larger", "longer"]
        for tag in ("confirm", "36", "zero")
        for row in evaluate(case, tag)
    )
    results.to_csv(HERE / "extra_refinement.csv", index=False, float_format="%.9g")
    for key, g in results.groupby(["run", "passes", "zero_weight"]):
        print(
            key,
            len(g),
            g.passed.sum(),
            g.nse.median(),
            g.volume_bias_pct.abs().median(),
            g.loc[~g.passed, "gauge"].tolist(),
        )
