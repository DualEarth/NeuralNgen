"""Quantify sensitivity to float32 runoff roundoff between two CPU batch sizes."""

import argparse
from dataclasses import asdict
from time import monotonic

import mc
import numpy as np
import pandas as pd
import torch
from measure import transfer
from serial_channel import route
from signals import describe, match_peaks
from timing_data import EXPERIMENT, HERE, REAL_CUT, checksum, infer, load_weights, read


def differences(c, a, b):
    q = np.abs(a - b)
    k = q.argmax()
    return {
        "max_abs_mm_h": q[k],
        "max_utc": str(c.utc[k].astype("datetime64[h]")),
        "q_archive_at_max": a[k],
        "q_repeat_at_max": b[k],
        "rms_mm_h": np.sqrt(np.mean(q**2)),
        "hours_gt_0p0001": np.count_nonzero(q > 1e-4),
        "hours_gt_0p001": np.count_nonzero(q > 1e-3),
        "hours_gt_0p01": np.count_nonzero(q > 1e-2),
    }


def other_steps(c, x):
    pars, _ = mc.parameters(c.gauge, asdict(c.network))
    lateral = x * (np.asarray(c.network.area_km2)[:, None] / 3.6)
    return mc.route(lateral, pars, c.network.downstream, 6)[0] / c.factor


def main(group):
    torch.set_num_threads(1)
    cases = read("real")
    rows = []
    start = monotonic()
    pairs = (
        [("identity", 101), ("carried", 101)]
        if group == "matched"
        else [("carried", 211), ("carried", 353)]
    )
    for name, seed in pairs:
        kind = "identity" if name == "identity" else "layers"
        base = EXPERIMENT / f"pilot_decade_{name}_{seed}_14"
        model = load_weights(base / "pass14.pt")
        if seed == 101:
            table = pd.read_csv(
                HERE / "real_101_14_hydraulics.csv", dtype={"gauge": str}
            )
            table = table[table.input.eq(kind)].set_index("gauge")
        else:
            table = pd.read_csv(
                HERE / f"real_seed_{seed}_checks.csv", dtype={"gauge": str}
            ).set_index("gauge")
        data = infer(cases, model, REAL_CUT.stop)
        print(name, seed, "inference", round(monotonic() - start, 1), flush=True)
        for c, batch in zip(cases, data):
            old = table.loc[c.gauge]
            assert checksum(batch) == old.local_sha256
            info = {"method": kind, "seed": seed, "gauge": c.gauge}
            with np.load(base / f"external14/{c.gauge}.npz") as saved:
                assert (
                    saved["digest"].item() == model.digest().hex()
                    and saved["split"].item() == REAL_CUT.stop
                )
                np.testing.assert_array_equal(saved["divides"], c.network.divide_ids)
                single = saved["local"][:, : REAL_CUT.stop]
                archive = saved["q"][: REAL_CUT.stop] / c.factor
            info["max_local_mm_h"] = float(np.max(abs(single - batch)))
            output = transfer(c, batch)
            assert checksum(output) == old.mc5_sha256
            exact = transfer(c, single)
            np.testing.assert_allclose(exact, archive, atol=1e-12, rtol=1e-12)
            y = c.outlet[REAL_CUT]
            peaks = match_peaks(y)
            candidates = {"mc5": (exact, output)}
            if np.max(abs(exact - output)) > 0.01:
                candidates["mc10"] = tuple(other_steps(c, x) for x in (single, batch))
                candidates["nonlinear"] = tuple(
                    route(c.network, x)[0] for x in (single, batch)
                )
                assert checksum(candidates["nonlinear"][1]) == old.routed_sha256
            for solver, (a, b) in candidates.items():
                before = describe(y, a[REAL_CUT], peaks)[0]
                after = describe(y, b[REAL_CUT], peaks)[0]
                stats = {
                    f"abs_{key}_diff": abs(before[key] - after[key])
                    for key in (
                        "nse",
                        "bias_pct",
                        "flow_lag_h",
                        "peak_lag_h",
                        "peak_ratio",
                    )
                }
                rows.append({**info, "solver": solver, **differences(c, a, b), **stats})
            print(name, seed, c.gauge, round(monotonic() - start, 1), flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(
            HERE / f"real_precision_{group}.csv", index=False, float_format="%.12g"
        )
    print(
        df.groupby("solver")[
            [
                "max_local_mm_h",
                "max_abs_mm_h",
                "hours_gt_0p01",
                "abs_nse_diff",
                "abs_bias_pct_diff",
                "abs_flow_lag_h_diff",
                "abs_peak_lag_h_diff",
            ]
        ]
        .max()
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["matched", "seeds"])
    main(parser.parse_args().group)
