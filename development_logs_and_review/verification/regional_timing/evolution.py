"""Follow the pre-channel timing of the same students at saved training passes."""

import argparse

import numpy as np
import pandas as pd
import torch
from signals import describe, lag, match_peaks, relative_shape
from timing_data import (
    CUTS,
    END,
    HERE,
    checksum,
    folder,
    infer,
    load_weights,
    projected,
    read,
)


def main(scenario, seed):
    cases = read(scenario)
    rows, windows = [], []
    for k in (1, 25, 50, 100):
        hashes = pd.read_csv(
            HERE / f"{scenario}_audit_{seed}_{k}.csv", dtype={"gauge": str}
        ).set_index(["gauge", "method", "period"])
        for method in ("identity", "layers"):
            model = load_weights(folder(scenario) / f"{method}_{seed}_{k}.pt")
            predictions = infer(cases, model, END)
            for c, p in zip(cases, predictions):
                truth = c.direct(c.truth)
                raw = c.direct(p)
                template = c.direct(projected(c, p))
                for period, cut in CUTS.items():
                    key = {
                        "scenario": scenario,
                        "seed": seed,
                        "gauge": c.gauge,
                        "method": method,
                        "pass_count": k,
                        "period": period,
                    }
                    evidence = hashes.loc[(c.gauge, method, period)]
                    assert checksum(p[:, cut]) == evidence.prediction_sha256
                    y = truth[cut]
                    q = raw[cut]
                    path = c.outlet[cut]
                    stats, _ = describe(y, q, match_peaks(y))
                    b, dr, _ = relative_shape(y, path, q)
                    rows.append(
                        {
                            **key,
                            **stats,
                            "shape_fraction": b,
                            "delta_r": dr,
                            "prediction_sha256": evidence.prediction_sha256,
                        }
                    )
                    if k == 100:
                        for level, ref, candidate in (
                            ("pooled", y, q),
                            ("outlet_projected", path, template[cut]),
                        ):
                            for span in (24, 48, 96):
                                info = {**key, "level": level, "correlation_span": span}
                                _, h, r = lag(ref, candidate, radius=span)
                                for radius in (24, 36, 48):
                                    stats, _ = describe(
                                        ref, candidate, match_peaks(ref, radius), radius
                                    )
                                    windows.append(
                                        {
                                            **info,
                                            "peak_span": radius,
                                            "flow_lag_h": h,
                                            "max_r": r,
                                            **{
                                                key: stats[key]
                                                for key in (
                                                    "peak_lag_h",
                                                    "peak_ratio",
                                                    "concentration_ratio",
                                                    "timed",
                                                    "edge_events",
                                                )
                                            },
                                        }
                                    )
            print(scenario, k, method, flush=True)
    trajectory = pd.DataFrame(rows)
    terminal = pd.read_csv(
        HERE / f"{scenario}_{seed}_100_timing.csv", dtype={"gauge": str}
    )
    fields = ["gauge", "method", "period"]
    a = trajectory.query("pass_count==100").set_index(fields).sort_index()
    b = (
        terminal.query("level=='pooled' and method in ['identity','layers']")
        .set_index(fields)
        .sort_index()
    )
    assert a.index.equals(b.index)
    for key in ["nse", "flow_lag_h", "peak_lag_h", "shape_fraction"]:
        np.testing.assert_allclose(a[key], b[key], atol=1e-7)
    trajectory.to_csv(
        HERE / f"{scenario}_trajectory_{seed}.csv", index=False, float_format="%.10g"
    )
    pd.DataFrame(windows).to_csv(
        HERE / f"{scenario}_sensitivity_{seed}.csv", index=False, float_format="%.10g"
    )
    print(
        trajectory.groupby(["period", "method", "pass_count"])[
            ["nse", "flow_lag_h", "peak_lag_h", "shape_fraction", "concentration_ratio"]
        ]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenario", choices=["replicated", "spatial"])
    cli.add_argument("--seed", type=int, default=101)
    args = cli.parse_args()
    torch.set_num_threads(1)
    main(args.scenario, args.seed)
