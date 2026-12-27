"""Equal-network comparisons with exact paired cluster resampling."""

import argparse
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
KEY = ["scenario", "seed", "pass_count", "period"]
STATISTICS = [
    "nse",
    "bias_pct",
    "flow_lag_h",
    "flow_whole_h",
    "flow_max_r",
    "rise_lag_h",
    "peak_lag_h",
    "centroid_lag_h",
    "peak_ratio",
    "volume_ratio",
    "concentration_ratio",
    "shape_fraction",
    "delta_r",
]


def weighted(x, w):
    use = np.isfinite(x)
    return np.average(x[use], weights=w[use]) if use.any() else np.nan


def rank(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or min(np.ptp(x[ok]), np.ptp(y[ok])) == 0:
        return np.nan
    return np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]


def spatial(group):
    loc = group[group.level.eq("divide")]
    pooled = group[~group.level.eq("divide")]
    cols = ["gauge", "level", "method"] + STATISTICS
    rows = pooled[cols].to_dict("records")
    space = []
    for g, data in loc.groupby("gauge"):
        for m, d in data.groupby("method"):
            rows.append(
                {
                    "gauge": g,
                    "level": "divide",
                    "method": m,
                    **{stat: weighted(d[stat], d.weight) for stat in STATISTICS},
                }
            )
        sub = data[data.method.eq("path")].set_index("divide").sort_index()
        w = sub.weight.to_numpy()
        p = sub.flow_lag_h.to_numpy()
        lags = data.pivot(index="divide", columns="method", values="flow_lag_h").loc[
            sub.index
        ]
        lagged = {name: lags[name].to_numpy() for name in lags}
        if "layers" in lags:
            lagged["difference"] = lagged["identity"] - lagged["layers"]
        for m, x in lagged.items():
            ok = np.isfinite(x) & np.isfinite(p)
            assert ok.sum() >= 5 and w.sum() > 0
            u = p[ok] - weighted(p[ok], w[ok])
            v = x[ok] - weighted(x[ok], w[ok])
            ss = np.sum(w[ok] * u**2)
            assert ss > 0
            space.append(
                {
                    "gauge": g,
                    "method": m,
                    "divides": ok.sum(),
                    "area": w[ok].sum(),
                    "lag_h": weighted(x, w),
                    "equal_divide_lag_h": np.nanmean(x),
                    "lag_sd_h": np.average(v**2, weights=w[ok]) ** 0.5,
                    "sd_ratio": (np.sum(w[ok] * v**2) / ss) ** 0.5,
                    "slope_vs_control": (w[ok] * u) @ v / ss,
                    "rho_control": rank(x, p),
                    "rho_km": rank(x, sub.path_km.to_numpy()),
                    "rho_delay": rank(x, sub.nominal_delay_h.to_numpy()),
                    "rho_slope": rank(x, sub.slope.to_numpy()),
                    "rho_elevation": rank(x, sub.elevation.to_numpy()),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(space)


@lru_cache(maxsize=8)
def resamples(n):
    samples = np.array(list(combinations_with_replacement(range(n), n)))
    counts = np.sum(samples[:, :, None] == np.arange(n), axis=1)
    combinations = factorial(n) // np.prod(
        np.array([factorial(i) for i in range(n + 1)])[counts], axis=1
    )
    assert combinations.sum() == n**n
    return samples, combinations


def spread(values):
    """Median over networks, percentile bootstrap and leave-one-out sensitivity."""
    x = values[np.isfinite(values)].copy()
    n = len(x)
    if n < 5:
        return None
    samples, freq = resamples(n)
    med = np.median(x[samples], axis=1)
    order = np.argsort(med)
    lower, upper = med[
        order[np.searchsorted(freq[order].cumsum(), np.array([0.025, 0.975]) * n**n)]
    ]
    loo = [np.median(np.delete(x, i)) for i in range(n)]
    return {
        "networks": n,
        "above_zero": np.sum(x > 0),
        "below_zero": np.sum(x < 0),
        "median": np.median(x),
        "lo_pct": lower,
        "hi_pct": upper,
        "loo_min": min(loo),
        "loo_max": max(loo),
        "min": x.min(),
        "max": x.max(),
    }


def pairs(data):
    for level, group in data.groupby("level"):
        methods = sorted(group.method.unique())
        if level == "outlet":
            comparisons = [
                ("identity_" + v, "layers_" + v)
                for v in ("direct", "nonlinear", "mc5", "projection")
            ]
            comparisons += [
                ("identity_" + v, "identity_direct")
                for v in ("nonlinear", "mc5", "projection")
            ]
            comparisons += [
                ("layers_" + v, "layers_direct")
                for v in ("nonlinear", "mc5", "projection")
            ]
            comparisons += [
                ("identity_nonlinear", "truth_twice"),
                ("layers_nonlinear", "layers_projection"),
            ]
        else:
            comparisons = [
                ("identity", "layers"),
                ("identity", "path"),
                ("layers", "path"),
            ]
        for name in STATISTICS:
            table = group.pivot(index="gauge", columns="method", values=name)
            if table.isna().all().all():
                continue
            for a, b in [(m, None) for m in methods] + comparisons:
                if a not in methods or (b is not None and b not in methods):
                    continue
                values = table[a]
                if b is not None:
                    values = values - table[b]
                stats = spread(values.to_numpy())
                if stats is not None:
                    yield {
                        "level": level,
                        "left": a,
                        "right": b,
                        "metric": name,
                        **stats,
                    }


def pulse_stats(tags):
    for tag in tags:
        scenario, seed, k = tag.split("_")
        d = pd.read_csv(HERE / f"{tag}_pulses.csv", dtype={"gauge": str})
        fields = [
            "peak_h",
            "half_h",
            "centroid_h",
            "positive_mm",
            "negative_mm",
            "net_mm",
            "peak_mm_h",
            "concentration",
        ]
        for (period, level), group in d.groupby(["period", "level"]):
            methods = sorted(group.method.unique())
            for metric in fields:
                table = group.pivot(
                    index=["gauge", "hour"], columns="method", values=metric
                )
                pairs = [
                    ("identity", "layers"),
                    ("identity", "truth"),
                    ("layers", "truth"),
                ]
                for a, b in [(m, None) for m in methods] + pairs:
                    if b and b not in methods:
                        continue
                    values = table[a] if b is None else table[a] - table[b]
                    count = values.notna().sum()
                    stats = spread(values.groupby(level="gauge").median().to_numpy())
                    if stats:
                        yield {
                            "scenario": scenario,
                            "seed": int(seed),
                            "pass_count": int(k),
                            "period": period,
                            "level": level,
                            "metric": metric,
                            "left": a,
                            "right": b,
                            "pulses": len(table),
                            "usable": count,
                            **stats,
                        }


def paired_weather(basins):
    data = basins[basins.scenario.isin(["replicated", "spatial"])]
    if data.scenario.nunique() < 2:
        return
    for key, d in data.groupby(["seed", "pass_count", "period", "level"]):
        for metric in [
            "flow_lag_h",
            "peak_lag_h",
            "concentration_ratio",
            "shape_fraction",
            "nse",
        ]:
            df = d.pivot(index=["scenario", "gauge"], columns="method", values=metric)
            comparisons = (
                [("identity", "layers")]
                if key[-1] != "outlet"
                else [
                    ("identity_nonlinear", "layers_nonlinear"),
                    ("identity_mc5", "layers_mc5"),
                ]
            )
            for a, b in [(m, None) for m in df.columns] + comparisons:
                values = df[a] if b is None else df[a] - df[b]
                contrast = values.loc["spatial"] - values.loc["replicated"]
                stats = spread(contrast.to_numpy())
                if stats:
                    yield {
                        "scenario": "spatial_minus_replicated",
                        "seed": key[0],
                        "pass_count": key[1],
                        "period": key[2],
                        "level": key[3],
                        "left": a,
                        "right": b,
                        "metric": metric,
                        **stats,
                    }


def summarize(tags):
    paths = pd.read_csv(HERE / "paths.csv", dtype={"gauge": str})
    assert len(paths) == 116 and len(paths.gauge.unique()) == 8
    raw = pd.concat(
        [pd.read_csv(HERE / f"{tag}_timing.csv", dtype={"gauge": str}) for tag in tags]
    )
    raw = raw.merge(paths, on=["gauge", "divide"], how="left", validate="m:1")
    assert raw.loc[raw.level.eq("divide"), "weight"].notna().all()
    summaries, relations, all_pairs, cross = [], [], [], []
    for key, group in raw.groupby(KEY):
        metadata = dict(zip(KEY, key))
        stats, ranks = spatial(group)
        all_pairs.extend({**metadata, **v} for v in pairs(stats))
        summaries.append(stats.assign(**metadata))
        relations.append(ranks.assign(**metadata))
        for level in ("divide", "pooled"):
            sub = stats[stats.level.eq(level)].pivot(
                index="gauge", columns="method", values="flow_lag_h"
            )
            for m in ("identity", "layers", "difference"):
                if m != "identity" and "layers" not in sub:
                    continue
                x = sub[m] if m != "difference" else sub.identity - sub.layers
                leave = [
                    rank(x.drop(i).to_numpy(), sub.path.drop(i).to_numpy())
                    for i in sub.index
                ]
                cross.append(
                    {
                        **metadata,
                        "level": level,
                        "method": m,
                        "rho_between_networks": rank(x.to_numpy(), sub.path.to_numpy()),
                        "loo_min": min(leave),
                        "loo_max": max(leave),
                    }
                )
    reports = {
        "basins": pd.concat(summaries),
        "within": pd.concat(relations),
        "between": pd.DataFrame(cross),
        "summary": pd.DataFrame(all_pairs),
        "pulse_summary": pd.DataFrame(pulse_stats(tags)),
        "weather_difference": pd.DataFrame(paired_weather(pd.concat(summaries))),
    }
    for name, table in reports.items():
        if table.empty:
            continue
        other = [col for col in table.columns if col not in KEY]
        table[KEY + other].to_csv(
            HERE / f"{name}.csv", index=False, float_format="%.9g"
        )
    print(
        reports["within"]
        .groupby(KEY + ["method"])[
            [
                "lag_h",
                "lag_sd_h",
                "sd_ratio",
                "slope_vs_control",
                "rho_km",
                "rho_control",
            ]
        ]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+")
    summarize(cli.parse_args().tags)
