"""Describe routed validation by groups defined with fitting data alone."""

import numpy as np
import pandas as pd
from source_data import CLOCK, VALIDATION, table, write

GROUPS = ("low", "middle", "high")
DESCRIPTORS = (
    "q_over_p",
    "cold_precip_pct",
    "q_top1_variance_pct",
    "q_zero_pct",
    "q_mm_per_day",
    "precip_positive_pct",
    "temp_c",
)


def source_records():
    weather = table("climate.csv").query("season=='all'")
    fit = weather.query("period=='train'").set_index("gauge")
    val = weather.query("period=='validation'").set_index("gauge")
    station = fit[list(DESCRIPTORS)].copy()
    station["validation_q_over_p"] = val.q_over_p
    station["coverage"] = val.valid / (CLOCK >= VALIDATION).sum()
    station["constant_ratio_bias"] = 100 * (fit.q_over_p / val.q_over_p - 1)
    for name in ("q_over_p", "cold_precip_pct"):
        station[name + "_group"] = pd.qcut(fit[name], 3, labels=GROUPS)
    s = table("climate_shifts.csv").join(station, on="gauge", validate="many_to_one")
    s["abs_bias"] = s.validation_bias.abs()
    s["passed"] = (s.validation_nse >= 0.5) & (s.abs_bias <= 25)
    s["modeled_q_over_p"] = s.validation_q_over_p * (1 + s.validation_bias / 100)
    simulated = table("decomposition.csv").query(
        "period=='validation' and mode=='direct'"
    )
    s = s.merge(
        simulated[["pass_count", "gauge", "bias_pct", "nse"]].rename(
            columns={"bias_pct": "direct_bias", "nse": "direct_nse"}
        ),
        on=["pass_count", "gauge"],
        validate="one_to_one",
    )
    s["direct_q_over_p"] = s.validation_q_over_p * (1 + s.direct_bias / 100)
    s["abs_routing_change"] = (s.modeled_q_over_p - s.direct_q_over_p).abs()
    s["bias_sign_change"] = np.sign(s.direct_bias) != np.sign(s.validation_bias)
    s["excess_q_over_p"] = s.modeled_q_over_p - s.validation_q_over_p
    s["abs_excess_q_over_p"] = s.excess_q_over_p.abs()
    s["abs_constant_ratio_bias"] = s.constant_ratio_bias.abs()
    s["improved_volume"] = s.abs_bias < s.abs_constant_ratio_bias
    assert len(s) == 123 and s.gauge.nunique() == 41
    np.testing.assert_allclose(s.validation_q_over_p / s.q_over_p, s.runoff_ratio_ratio)
    return s


def groups(s):
    for p, a in s.groupby("pass_count"):
        for descriptor in ("q_over_p", "cold_precip_pct"):
            for level, x in a.groupby(descriptor + "_group", observed=True):
                assert len(x) in (13, 14)
                for mask, f in (
                    ("all", x),
                    ("coverage_90", x[x.coverage >= 0.9]),
                ):
                    yield {
                        "pass_count": p,
                        "feature": descriptor,
                        "group": level,
                        "sample": mask,
                        "gauges": len(f),
                        "minimum": f[descriptor].min(),
                        "maximum": f[descriptor].max(),
                        "passed": f.passed.sum(),
                        "positive_bias": (f.validation_bias > 0).sum(),
                        "sign_changes": f.bias_sign_change.sum(),
                        "better_than_constant_ratio": f.improved_volume.sum(),
                        **{
                            "med_" + key: f[key].median()
                            for key in (
                                "fit_nse",
                                "validation_nse",
                                "abs_bias",
                                "validation_bias",
                                "q_over_p",
                                "validation_q_over_p",
                                "modeled_q_over_p",
                                "direct_q_over_p",
                                "abs_routing_change",
                                "excess_q_over_p",
                                "abs_excess_q_over_p",
                                "abs_constant_ratio_bias",
                                "temp_c",
                                "cold_precip_pct",
                                "precip_ratio_matched",
                                "flow_ratio_matched",
                                "delta_cold_share_pt_matched",
                                "sd_ratio",
                                "rmse_ratio",
                            )
                        },
                    }


def overall(s):
    for p, a in s.groupby("pass_count"):
        yield {
            "pass_count": p,
            "gauges": len(a),
            "sign_changes": a.bias_sign_change.sum(),
            "med_abs_routing_change": a.abs_routing_change.median(),
            "max_abs_routing_change": a.abs_routing_change.max(),
            "med_abs_bias": a.abs_bias.median(),
            "med_abs_constant_ratio_bias": a.abs_constant_ratio_bias.median(),
            "better_than_constant_ratio": a.improved_volume.sum(),
            **{
                key + "_iqr": a[key].quantile(0.75) - a[key].quantile(0.25)
                for key in (
                    "validation_q_over_p",
                    "direct_q_over_p",
                    "modeled_q_over_p",
                )
            },
        }


def agreement(x, y, huc):
    rx, ry = x.rank(), y.rank()
    within = (rx - rx.groupby(huc).transform("mean")).corr(
        ry - ry.groupby(huc).transform("mean")
    )
    values = []
    for region in huc.unique():
        keep = huc != region
        values.append(x[keep].rank().corr(y[keep].rank()))
    return {
        "spearman": rx.corr(ry),
        "centered_ranks": within,
        "omit_huc2_min": min(values),
        "omit_huc2_max": max(values),
    }


def correlations(s):
    for p, a in s.groupby("pass_count"):
        for k in DESCRIPTORS:
            for outcome in ("validation_nse", "abs_bias", "validation_q_over_p"):
                yield {
                    "pass_count": p,
                    "feature": k,
                    "outcome": outcome,
                    **agreement(a[k], a[outcome], a.huc_02),
                }


if __name__ == "__main__":
    records = source_records()
    write(records, "regimes.csv")
    write(list(groups(records)), "regime_summary.csv")
    write(list(overall(records)), "runoff_ratios.csv")
    write(list(correlations(records)), "regime_associations.csv")
