"""Score fixed weights through independent hydraulic operators at paired UTC hours."""

import argparse

import numpy as np
import pandas as pd
from diagnose import CHECKS, PERIODS, SCRATCH, lag, score
from mc import HERE, SETTINGS, WORK, experiment, parameters


def comparison(y, simulated, ref):
    return {
        **score(y, simulated),
        "difference_volume_pct": 100 * (simulated.sum() / ref.sum() - 1),
        "difference_integrated_pct": 100 * np.abs(simulated - ref).sum() / ref.sum(),
        "lag_vs_reference_h": lag(ref, simulated)[0],
        "nse_vs_reference": 1 - ((simulated - ref) ** 2).mean() / ref.var(),
    }


def gather(g, info, epoch, require):
    meta = {"gauge": g, "pass_count": CHECKS[epoch]}
    with np.load(SCRATCH / f"e{epoch}/{g}_reference.npz") as d:
        observed = d["observed"]
        direct = d["direct"]
        assert info["case_signature"] == d["signature"]
        modes = {}
        ref = SCRATCH / f"e{epoch}/{g}.npz"
        if ref.is_file() or require:
            with np.load(ref) as truth:
                assert (
                    d["digest"] == truth["digest"]
                    and d["signature"] == truth["signature"]
                )
                modes["sv"] = truth["q"]
        else:
            return []
        for setting in SETTINGS:
            file = WORK / f"init_e{epoch}_{g}_{setting}.npz"
            if not require and not file.is_file():
                continue
            with np.load(file) as data:
                assert (
                    data["digest"] == d["digest"]
                    and data["signature"] == d["signature"]
                )
                modes[setting] = data["q"][0]
                if setting == "mc5":
                    modes["trap5"] = data["q"][1]
                    modes["end5"] = data["q"][2]
    rows = []
    for p, cut in PERIODS.items():
        for m, q in modes.items():
            ref = "sv" if m in ("sv", "mc5") else "mc5"
            paired = comparison(observed[cut], q[cut], modes[ref][cut])
            rows.append(
                {
                    **meta,
                    "mode": m,
                    "period": p,
                    "reference": ref,
                    "full_out_in_pct": 100 * (q.sum() / direct.sum() - 1),
                    "nse_difference": paired["nse"]
                    - score(observed[cut], modes[ref][cut])["nse"],
                    **paired,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    rows = []
    sect = []
    for g, b in experiment().items():
        net = b["network"]
        x, y = parameters(g, net)
        ratio = y[:, 6] / x[:, 6]
        sect.append(
            {
                "gauge": g,
                "n": len(x),
                "corrected": int((np.abs(ratio - 1) > 1e-5).sum()),
                "ratio_min": ratio.min(),
                "ratio_max": ratio.max(),
                "ratio_median": np.median(ratio),
                "over_25pct_difference": int((np.abs(ratio - 1) > 0.25).sum()),
            }
        )
        for e in CHECKS:
            rows.extend(gather(g, b, e, not args.partial))
    d = pd.DataFrame(rows)
    if not args.partial:
        assert len(d) == 41 * 3 * 2 * 7
        assert d.groupby(["pass_count", "mode", "period"]).gauge.nunique().min() == 41
    folder = WORK if args.partial else HERE
    pd.DataFrame(sect).to_csv(
        folder / "sections.csv", index=False, float_format="%.10g"
    )
    d.to_csv(folder / "comparisons.csv", index=False, float_format="%.10g")
    summary = (
        d.groupby(["period", "pass_count", "mode", "reference"])
        .agg(
            gauges=("gauge", "size"),
            passed=("passed", "sum"),
            median_nse=("nse", "median"),
            abs_bias=("bias_pct", lambda x: x.abs().median()),
            median_lag_h=("lag_h", "median"),
            abs_mean_dif_pct=("difference_integrated_pct", "median"),
            q90_dif_pct=("difference_integrated_pct", lambda x: x.quantile(0.9)),
            median_lag_vs_ref=("lag_vs_reference_h", "median"),
            abs_nse_dif=("nse_difference", lambda x: x.abs().median()),
            nse_dif=("nse_difference", "median"),
            nse_vs_reference=("nse_vs_reference", "median"),
            output_minus_input_pct=("full_out_in_pct", "median"),
        )
        .reset_index()
    )
    summary.to_csv(folder / "transfer_summary.csv", index=False, float_format="%.10g")
    print(summary[summary.period == "validation"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
