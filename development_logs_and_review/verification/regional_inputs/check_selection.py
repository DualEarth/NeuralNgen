"""Audit source-only checkpoint ranking against the paired user criterion."""

import numpy as np
import pandas as pd
from source_data import CAMELS, RUN, table, write

DRAWS = 20000
SEED = 927
DIRECTION = {
    "loss": -1,
    "pass_rate": 1,
    "median_nse": 1,
    "median_abs_bias": -1,
    "mean_nnse": 1,
}
PERIOD = {"train": "fitting_history", "validation": "validation_history"}


def history(period):
    sources = table("sources.csv")[["gauge", "location", "area_km2", "header_km2"]]
    names = pd.read_csv(
        CAMELS / "camels_attributes_v2.0/camels_name.txt", sep=";", dtype=str
    ).rename(columns={"gauge_id": "gauge"})
    data = pd.read_csv(RUN / f"{PERIOD[period]}.csv")
    result = data.merge(
        sources, left_on="location_id", right_on="location", validate="many_to_one"
    ).merge(names, on="gauge", validate="many_to_one")
    assert len(result) == len(data) == 123
    assert result.status.eq("ok").all()
    assert np.isfinite(result[["nse", "normalized_mse", "volume_bias_pct"]]).all().all()
    result["absolute_bias_pct"] = result.volume_bias_pct.abs()
    result["win"] = (result.nse >= 0.5) & (result.absolute_bias_pct <= 25)
    result["nnse"] = 1 / (2 - result.nse)
    result["sigma_m3s"] = result.rmse_m3s / np.sqrt(1 - result.nse)
    result["scale_m3s"] = result.rmse_m3s / np.sqrt(result.normalized_mse)
    return result.sort_values(["pass_count", "gauge"]).reset_index(drop=True)


def wide(data, column):
    return data.pivot(index="gauge", columns="pass_count", values=column)


def weighted_median(x, weights):
    # Exact median, including the mean of the middle pair for even replicates.
    order = np.argsort(x)
    cum = np.cumsum(weights[:, order], axis=1)
    lower = (cum >= (cum[:, [-1]] + 1) // 2).argmax(axis=1)
    upper = (cum > cum[:, [-1]] // 2).argmax(axis=1)
    return 0.5 * (x[order[lower]] + x[order[upper]])


def scores(data, weights):
    w = weights / weights.sum(axis=1, keepdims=True)
    return {
        "loss": w @ wide(data, "normalized_mse").to_numpy(),
        "pass_rate": (weights @ wide(data, "win").to_numpy())
        / weights.sum(axis=1, keepdims=True),
        "median_nse": np.column_stack(
            [weighted_median(x, weights) for x in wide(data, "nse").to_numpy().T]
        ),
        "median_abs_bias": np.column_stack(
            [
                weighted_median(x, weights)
                for x in wide(data, "absolute_bias_pct").to_numpy().T
            ]
        ),
        "mean_nnse": w @ wide(data, "nnse").to_numpy(),
    }


def winners(results):
    # Proposed ordering for the paired threshold. A tie at the threshold
    # is settled by median skill, then median absolute volume error.
    ok = np.ones_like(results["pass_rate"], dtype=bool)
    for key in ("pass_rate", "median_nse", "median_abs_bias"):
        y = results[key] * DIRECTION[key]
        best = np.where(ok, y, -np.inf).max(axis=1, keepdims=True)
        ok &= y == best
    return ok.argmax(axis=1)


def folds(data):
    ids = wide(data, "win").index
    attrs = data[data.pass_count == 72].set_index("gauge").loc[ids]
    huc = attrs.huc_02
    masks = {
        "all": np.ones(len(ids), dtype=bool),
        "coverage_90": attrs.valid >= 0.9 * attrs.hours,
        "without_02297310_and_02472000": ~ids.isin(["02297310", "02472000"]),
    }
    for g in ids:
        masks[f"without_{g}"] = ids != g
    for block in sorted(set(huc)):
        masks[f"without_HUC_{block}"] = huc != block
    w = np.asarray(list(masks.values()), dtype=int)
    values = scores(data, w)
    passes = wide(data, "win").columns.to_numpy()
    pick = winners(values)
    rows = []
    for i, name in enumerate(masks):
        for j, count in enumerate(passes):
            rows.append(
                {
                    "sample": name,
                    "gauges": w[i].sum(),
                    "pass_count": count,
                    "paired_choice": j == pick[i],
                    "loss_choice": j == np.argmin(values["loss"][i]),
                    **{key: value[i, j] for key, value in values.items()},
                }
            )
    return pd.DataFrame(rows)


def bootstrap(data):
    ids = wide(data, "win").index
    huc = data[data.pass_count == 72].set_index("gauge").loc[ids].huc_02
    rng = np.random.default_rng(SEED)
    passes = wide(data, "win").columns.to_numpy()
    rows = []
    for unit, group in [("gauge", ids), ("huc_02", huc)]:
        groups, labels = np.unique(group, return_inverse=True)
        n = len(groups)
        # Sample whole blocks and preserve each selected block's gauge count.
        w = rng.multinomial(n, np.ones(n) / n, size=DRAWS)[:, labels]
        values = scores(data, w)
        pick = winners(values)
        for key, y in values.items():
            z = y * DIRECTION[key]
            high = z.max(axis=1, keepdims=True)
            top = z >= high - 1e-12
            strict = top & (top.sum(axis=1, keepdims=True) == 1)
            delta = y[:, 2] - y[:, 0]
            low, mid, upper = np.quantile(delta, [0.025, 0.5, 0.975])
            for j, count in enumerate(passes):
                rows.append(
                    {
                        "resample_unit": unit,
                        "blocks": n,
                        "seed": SEED,
                        "draws": DRAWS,
                        "criterion": key,
                        "pass_count": count,
                        "strict_best_pct": 100 * strict[:, j].mean(),
                        "tied_best_pct": 100 * (top[:, j] & ~strict[:, j]).mean(),
                        "paired_choice_pct": 100 * (pick == j).mean()
                        if key == "pass_rate"
                        else None,
                        "delta_162_minus_72_p025": low,
                        "delta_162_minus_72_p50": mid,
                        "delta_162_minus_72_p975": upper,
                        "prefers_162_to_72_pct": 100
                        * (delta * DIRECTION[key] > 1e-12).mean(),
                    }
                )
    return rows


def influence(data):
    s = data[data.pass_count == 72].set_index("gauge")
    result = s[["huc_02", "gauge_name", "valid"]].copy()
    for field in ("normalized_mse", "nse", "absolute_bias_pct", "win"):
        pivot = wide(data, field)
        for count in pivot.columns:
            result[f"{field}_{count}"] = pivot[count]
        result[f"delta_{field}"] = pivot[162].astype(float) - pivot[72].astype(float)
    result["validation_weight"] = np.square(s.sigma_m3s / s.scale_m3s)
    np.testing.assert_allclose(
        result.validation_weight * (1 - result.nse_162), result.normalized_mse_162
    )
    result["delta_loss_contribution"] = result.delta_normalized_mse / len(result)
    return result.sort_values("delta_loss_contribution", ascending=False).reset_index()


if __name__ == "__main__":
    validation = history("validation")
    fit = history("train")
    np.testing.assert_allclose(fit.scale_m3s, validation.scale_m3s)
    np.testing.assert_allclose(fit.sigma_m3s + 0.1 * fit.area_km2 / 3.6, fit.scale_m3s)
    drop = folds(validation)
    full = drop[drop["sample"] == "all"]
    recorded = pd.read_csv(RUN / "history.csv")
    np.testing.assert_allclose(full.loss, recorded.validation_loss)
    np.testing.assert_allclose(full.median_nse, recorded.median_nse)
    np.testing.assert_allclose(full.median_abs_bias, recorded.median_abs_bias_pct)
    np.testing.assert_allclose(full.pass_rate * 41, recorded.passed_gauges)
    write(drop, "selection_folds.csv")
    write(bootstrap(validation), "selection_bootstrap.csv")
    write(influence(validation), "selection_by_station.csv")
