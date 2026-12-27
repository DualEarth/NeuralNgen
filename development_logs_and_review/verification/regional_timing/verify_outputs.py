"""Independently reproduce known training and prediction targets before timing tests."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from serial_channel import route
from timing_data import (
    CUTS,
    END,
    HERE,
    checksum,
    folder,
    infer,
    load_weights,
    metrics,
    projected,
    read,
)


def compare_models(cases, kind, seed, k, methods):
    rows = []
    for method in methods:
        prefix = folder(kind) / f"{method}_{seed}_{k}"
        model = load_weights(prefix.with_suffix(".pt"))
        predictions = infer(cases, model, END)
        scores = pd.read_csv(
            Path(str(prefix) + "_evaluation.csv"),
            dtype={"gauge": str},
            float_precision="round_trip",
        )
        assert set(scores.gauge) == {c.gauge for c in cases}
        assert (
            set(scores.method) == {method}
            and set(scores.seed) == {seed}
            and set(scores.pass_count) == {k}
        )
        for c, pred in zip(cases, predictions):
            print(kind, seed, k, method, c.gauge, flush=True)
            archived = scores.loc[scores.gauge.eq(c.gauge)]
            n = len(c.network)
            assert archived.level.eq("divide").sum() == n * 2
            has_gauge = archived.level.eq("gauge").any()
            gauge, audit = route(c.network, pred) if has_gauge else (None, {})
            for period, cut in CUTS.items():
                sub = archived[archived.period.eq(period)].set_index("location")
                checks = []
                for i, d in enumerate(c.network.divide_ids):
                    test = metrics(c.truth[i, cut], pred[i, cut])
                    checks.append([abs(sub.loc[d, v] - x) for v, x in test.items()])
                nse, bias, rmse = np.max(checks, axis=0)
                row = {
                    "scenario": kind,
                    "seed": seed,
                    "method": method,
                    "pass_count": k,
                    "gauge": c.gauge,
                    "period": period,
                    "divides": n,
                    "model_sha256": model.digest().hex(),
                    "prediction_sha256": checksum(pred[:, cut]),
                    "local_max_nse_diff": nse,
                    "local_max_bias_pp": bias,
                    "local_max_rmse_diff": rmse,
                    **audit,
                }
                if has_gauge:
                    fixed = sub[sub.level.eq("gauge")].iloc[0]
                    calculated = metrics(
                        c.outlet[cut] * c.factor, gauge[cut] * c.factor
                    )
                    for key, x in calculated.items():
                        row[f"outlet_{key}_diff"] = abs(fixed[key] - x)
                    row["routed_sha256"] = checksum(gauge[cut])
                rows.append(row)
    return pd.DataFrame(rows)


def verify_reference(cases, kind):
    records = []
    for c in cases:
        start = time.monotonic()
        y, audit = route(c.network, c.truth, check=True)
        # Projection is a deliberately approximate comparison. Require exact agreement
        # between the training implementation and per-divide linear convolution.
        z = c.direct(projected(c, c.truth, verify=True))
        diff = (c.outlet - y) * c.factor
        record = {
            "scenario": kind,
            "gauge": c.gauge,
            "hours": len(y),
            "divides": len(c.network),
            "forcing_sha256": checksum(c.weather),
            "truth_sha256": checksum(c.truth),
            "reference_outlet_sha256": checksum(c.outlet),
            "serial_outlet_sha256": checksum(y),
            "max_abs_m3_s": float(np.max(abs(diff))),
            "rms_m3_s": float(np.mean(diff**2) ** 0.5),
            **audit,
        }
        for period, cut in CUTS.items():
            record[f"projected_nse_{period}"] = metrics(c.outlet[cut], z[cut])["nse"]
        print(
            kind,
            c.gauge,
            round(time.monotonic() - start, 2),
            record["max_abs_m3_s"],
            flush=True,
        )
        records.append(record)
    data = pd.DataFrame(records)
    data.to_csv(HERE / f"{kind}_reference.csv", index=False, float_format="%.10g")
    assert (data.max_abs_m3_s < 1e-7).all()


def run(args):
    torch.set_num_threads(1)
    cases = read(args.scenario)
    if args.reference:
        verify_reference(cases, args.scenario)
    for seed in args.seeds:
        for k in args.checkpoints:
            table = compare_models(
                cases, args.scenario, seed, k, ["identity", "layers"]
            )
            assert np.isfinite(table.select_dtypes("number").to_numpy()).all()
            table.to_csv(
                HERE / f"{args.scenario}_audit_{seed}_{k}.csv",
                index=False,
                float_format="%.10g",
            )
            print(table.filter(regex="diff|_pp").max(), flush=True)
            # CPU versus GPU recurrent inference and nonlinear routing need not
            # land on the same final bit. Reject materially different inputs.
            assert table.local_max_nse_diff.max() < 0.001
            assert table.local_max_bias_pp.max() < 0.05
            if "outlet_nse_diff" in table:
                assert table.outlet_nse_diff.max() < 0.001
                assert table.outlet_bias_pct_diff.max() < 0.05


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("replicated", "spatial"))
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--checkpoints", type=int, nargs="*", default=[100])
    run(parser.parse_args())
