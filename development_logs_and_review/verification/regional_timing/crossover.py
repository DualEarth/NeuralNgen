"""Separate changes to the evaluation rainfall field from changes to the fitted weights."""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from measure import evaluate, simulate
from summarize import spatial, spread
from timing_data import CUTS, END, HERE, folder, infer, load_weights, projected, read

SCENARIOS = ("replicated", "spatial")
METRICS = (
    "nse",
    "flow_lag_h",
    "rise_lag_h",
    "peak_lag_h",
    "concentration_ratio",
    "shape_fraction",
)


def responses(train, weather, cases):
    """Apply one weather treatment to the final students of the opposite treatment."""
    start = monotonic()
    models = {}
    for kind in ("identity", "layers"):
        model = load_weights(folder(train) / f"{kind}_101_100.pt")
        archive = pd.read_csv(HERE / f"{train}_audit_101_100.csv")
        assert set(archive.loc[archive.method == kind, "model_sha256"]) == {
            model.digest().hex()
        }
        models[kind] = infer(cases, model, END)
    audit = []
    table = []
    for j, c in enumerate(cases):
        records, log = simulate(c, {name: values[j] for name, values in models.items()})
        reference = c.truth
        travel = projected(c, reference)
        records["truth"] = {
            "local": reference,
            "path": travel,
            "direct": c.direct(reference),
            "projection": c.direct(travel),
            "nonlinear": c.outlet,
        }
        meta = {"train": train, "weather": weather, "gauge": c.gauge}
        audit.extend({**meta, **r} for r in log)
        for period, cut in CUTS.items():
            evaluate(c, records, meta, period, cut, 36, table, None)
        print(train, weather, c.gauge, round(monotonic() - start, 1), flush=True)
    return pd.DataFrame(table), pd.DataFrame(audit)


def summarize(frame):
    maps = pd.read_csv(HERE / "paths.csv", dtype={"gauge": str})
    frame = frame.merge(maps, on=["gauge", "divide"], how="left", validate="m:1")
    entries = []
    for (training, weather, period), group in frame.groupby(
        ["train", "weather", "period"]
    ):
        summary, _ = spatial(group)
        # Retain the pre-channel comparison with known local rates, plus
        # actual outlet scores following the nonlinear and independent routes.
        use = summary.method.isin(
            [
                "identity",
                "layers",
                "identity_nonlinear",
                "layers_nonlinear",
                "identity_mc5",
                "layers_mc5",
            ]
        )
        entries.append(
            summary.loc[use].assign(train=training, weather=weather, period=period)
        )
    basins = pd.concat(entries)
    assert len(basins) == 4 * 2 * 8 * 8
    contrasts = []
    for (period, level, method), group in basins.groupby(["period", "level", "method"]):
        for metric in METRICS:
            vals = group.pivot(
                index="gauge", columns=["train", "weather"], values=metric
            )
            rr = vals["replicated", "replicated"]
            rs = vals["replicated", "spatial"]
            sr = vals["spatial", "replicated"]
            ss = vals["spatial", "spatial"]
            estimates = {
                "train_effect_test_spatial": ss - rs,
                "train_effect_test_replicated": sr - rr,
                "weather_effect_train_replicated": rs - rr,
                "weather_effect_train_spatial": ss - sr,
                "interaction": ss - rs - sr + rr,
            }
            for name, x in estimates.items():
                stats = spread(x.to_numpy())
                if stats:
                    contrasts.append(
                        {
                            "period": period,
                            "level": level,
                            "method": method,
                            "metric": metric,
                            "contrast": name,
                            **stats,
                        }
                    )
    basins.to_csv(HERE / "crossed_basins.csv", index=False, float_format="%.10g")
    pd.DataFrame(contrasts).to_csv(
        HERE / "crossed_contrasts.csv", index=False, float_format="%.10g"
    )
    print(
        basins.query(
            "level=='pooled' or (level=='outlet' and method.str.endswith('nonlinear'))",
            engine="python",
        )
        .groupby(["period", "train", "weather", "method"])[
            ["nse", "flow_lag_h", "shape_fraction"]
        ]
        .median()
        .round(3)
        .to_string()
    )


def main():
    torch.set_num_threads(1)
    source = {kind: read(kind) for kind in SCENARIOS}
    for left, right in zip(*source.values()):
        assert (
            left.gauge == right.gauge
            and left.network.divide_ids == right.network.divide_ids
        )
        np.testing.assert_array_equal(left.utc, right.utc)
        np.testing.assert_array_equal(left.attributes, right.attributes)
        np.testing.assert_array_equal(left.taps, right.taps)
        np.testing.assert_array_equal(left.weather[:, :, 1], right.weather[:, :, 1])
        np.testing.assert_allclose(
            left.direct(left.weather[:, :, 0]),
            right.direct(right.weather[:, :, 0]),
            atol=1e-11,
            rtol=1e-10,
        )
        assert np.max(abs(left.weather[:, :, 0] - right.weather[:, :, 0])) > 0
    tables = []
    audits = []
    for j, train in enumerate(SCENARIOS):
        own = pd.read_csv(HERE / f"{train}_101_100_timing.csv", dtype={"gauge": str})
        tables.append(own.assign(train=train, weather=train))
        weather = SCENARIOS[1 - j]
        new, audit = responses(train, weather, source[weather])
        tables.append(new)
        audits.append(audit)
    pd.concat(audits).to_csv(
        HERE / "crossed_checks.csv", index=False, float_format="%.10g"
    )
    summarize(pd.concat(tables))


if __name__ == "__main__":
    main()
