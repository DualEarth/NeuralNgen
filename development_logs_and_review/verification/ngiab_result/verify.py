"""Verify and summarize the completed NGIAB experiment with pandas and NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
RUN = ROOT / "runs/ngiab_regional_v1"
HOLD = RUN / "holdout"
DATA = Path("/data/ngen/regional")
REGISTRY = ROOT / "configs/ngiab_regional/stations.csv"
PASSES = (7, 10, 14)
PERIODS = ("full", "train", "validation", "test")
EDGES = pd.to_datetime(
    ["2018-09-01", "2018-10-01", "2022-10-01", "2023-10-01", "2024-06-01"]
)
CLOCK = pd.date_range(EDGES[0], EDGES[-1], inclusive="left", freq="h")
FEATURES = ["gauge", "name", "state", "regime", "location_id", "divides"]
SEED = 101
DRAWS = 10_000


def read(path):
    return pd.read_csv(
        path, dtype={"gauge": str, "usgs_id": str}, float_precision="round_trip"
    )


def load(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def metrics(stations):
    """Attach the eight-digit USGS IDs to the reach and junction records."""
    registry = stations[FEATURES]
    sources = pd.concat(
        [
            read(RUN / f"{name}_history.csv").assign(period=period)
            for name, period in (("fitting", "train"), ("validation", "validation"))
        ],
        ignore_index=True,
    ).merge(registry, on="location_id", how="left", validate="many_to_one")
    sources["delta_nse"] = sources.nse - sources.direct_nse
    reserve = read(HOLD / "metrics.csv").rename(columns={"usgs_id": "gauge"})
    reserve = reserve.merge(
        registry, on=["gauge", "location_id"], how="left", validate="many_to_one"
    )
    reserve["pass_count"] = load(RUN / "handoff.json")["pass_count"]
    reserve["peak_error_pct"] = 100 * (
        reserve.predicted_peak_m3s / reserve.observed_peak_m3s - 1
    )
    for table in (sources, reserve):
        require(table.status.eq("ok").all(), "Undefined scores")
        table["passed"] = (
            table.nse.ge(0.5) & table.volume_bias_pct.abs().le(25)
        ).astype(int)
    cols = FEATURES + [
        "period",
        "pass_count",
        "nse",
        "volume_bias_pct",
        "passed",
        "valid",
        "hours",
        "rmse_m3s",
    ]
    direct = [
        "direct_nse",
        "direct_volume_bias_pct",
        "delta_nse",
        "direct_correlation_lag_h",
        "routed_correlation_lag_h",
    ]
    peaks = [
        "observed_peak_m3s",
        "predicted_peak_m3s",
        "peak_error_pct",
        "max_abs_balance_m3",
    ]
    return sources[cols + direct], reserve[cols + peaks]


def summarize(frame, keys):
    """Use one vote per station and phase, with equal station weight."""
    rows = []
    for labels, g in frame.groupby(keys, sort=False):
        row = dict(zip(keys, labels if isinstance(labels, tuple) else (labels,)))
        row.update(
            basins=len(g),
            median_nse=g.nse.median(),
            median_abs_bias_pct=g.volume_bias_pct.abs().median(),
            median_bias_pct=g.volume_bias_pct.median(),
            passed=g.passed.sum(),
            passed_nse=g.nse.ge(0.5).sum(),
            passed_bias=g.volume_bias_pct.abs().le(25).sum(),
            negative_nse=g.nse.lt(0).sum(),
            negative_bias=g.volume_bias_pct.lt(0).sum(),
        )
        if "direct_nse" in g:
            row.update(
                median_direct_nse=g.direct_nse.median(),
                median_direct_bias_pct=g.direct_volume_bias_pct.median(),
                median_delta_nse=g.delta_nse.median(),
                improved_nse=g.delta_nse.gt(0).sum(),
            )
        else:
            row.update(
                median_peak_error_pct=g.peak_error_pct.median(),
                negative_peak_error=g.peak_error_pct.lt(0).sum(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap(sources, reserve):
    """Draw complete watersheds, retaining the direct and routed pair in each draw."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    rows = []

    def sample(n, **columns):
        indices = rng.integers(n, size=(DRAWS, n))
        for metric, xs in columns.items():
            fn = np.mean if metric == "pass_fraction" else np.median
            estimates = fn(xs.to_numpy()[indices], axis=1)
            lo, hi = np.quantile(estimates, [0.025, 0.975], method="linear")
            rows.append([metric, n, fn(xs), lo, hi, SEED, DRAWS])

    test = reserve[reserve.period == "test"].sort_values("gauge")
    sample(
        len(test),
        median_nse=test.nse,
        median_abs_bias_pct=test.volume_bias_pct.abs(),
        pass_fraction=test.passed,
    )
    final = sources[
        (sources.period == "validation") & (sources.pass_count == PASSES[-1])
    ].sort_values("location_id")
    sample(len(final), median_delta_nse=final.delta_nse)
    return pd.DataFrame(
        rows,
        columns=["metric", "basins", "estimate", "lower", "upper", "seed", "draws"],
    )


def tables(sources, reserve):
    return {
        "sources": sources,
        "holdout": reserve,
        "source_summary": summarize(sources, ["period", "pass_count"]),
        "holdout_summary": summarize(reserve, ["period"]),
        "regimes": summarize(reserve, ["period", "regime"]),
        "bootstrap": bootstrap(sources, reserve),
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_provenance(stations):
    plan = load(DATA / "manifest.json")
    p = load(HOLD / "provenance.json")
    study = load(RUN / "study.json")
    split = load(RUN.with_suffix(".split.json"))
    require(
        stations.gauge.nunique()
        == stations.location_id.nunique()
        == len(stations)
        == 80,
        "Station identity",
    )
    for role, label, n, divides in [
        ("train", "train", 60, 2888),
        ("reserve", "holdout", 20, 951),
    ]:
        sample = stations[stations.role == role]
        ids = sample.gauge.tolist()
        require(len(ids) == n and sample.divides.sum() == divides, role)
        require(ids == list(plan[role]) == p[label] == split[label], f"{role} split")
        for gauge in ids:
            require(Path(plan[role][gauge]) == DATA / gauge / "inputs/case.json", gauge)
    for basin, row in zip(
        study["basins"], stations[stations.role == "train"].itertuples(), strict=True
    ):
        require(
            [g["location_id"] for g in basin["gauges"]] == [row.location_id]
            and len(basin["network"]["divide_ids"]) == row.divides,
            row.gauge,
        )
    handoff = load(RUN / "handoff.json")
    require(
        p["model_sha256"] == handoff["model_sha256"]
        and p["fit_signature"] == study["fingerprint"]
        and p["response_fit"] == study["response_fit"]
        and p["response_fit"]["evaluation_passes"] == list(PASSES)
        and p["best"] == load(RUN / "best.json")
        and not p["holdout_pairs_sharing_divides"],
        "Training provenance",
    )
    dates = p["holdout_calendar"] + [p["holdout_stop_exclusive"]]
    require(
        pd.to_datetime(dates, utc=True).tz_localize(None).equals(EDGES), "Holdout dates"
    )
    require(
        len(p["input_sha256"]) == 179 and len(p["output_sha256"]) == 22,
        "File inventory",
    )
    for paths, root in [(p["input_sha256"], ROOT), (p["output_sha256"], HOLD)]:
        for name, expected in paths.items():
            require(sha256(root / name) == expected, f"File changed: {name}")


def check_hourly(stations, sources, reserve):
    """Use the original gauge series, including gaps, for the paired-hour check."""
    observations = {}
    for row in stations.itertuples():
        path = DATA / row.gauge / "observations.csv"
        meta = load(path.with_suffix(".json"))
        require(
            sha256(path) == meta["csv_sha256"]
            and meta["gauges"][row.gauge]["location_id"] == row.location_id,
            row.gauge,
        )
        data = read(path)
        require(
            data.location_id.eq(row.location_id).all()
            and pd.DatetimeIndex(pd.to_datetime(data.time, utc=True))
            .tz_localize(None)
            .equals(CLOCK),
            row.gauge,
        )
        observations[row.gauge] = data.discharge_m3s.to_numpy()

    bounds = CLOCK.searchsorted(EDGES)
    cuts = {k: slice(a, b) for k, a, b in zip(PERIODS[1:], bounds[1:-1], bounds[2:])}
    cuts["full"] = slice(bounds[1], bounds[-1])

    def verify(row, frame):
        cut = cuts[row.period]
        obs = observations[row.gauge][cut]
        mask = np.isfinite(obs)
        require(row.valid == mask.sum() and row.hours == len(obs), row.gauge)
        if frame is None:  # Fitting replay archives contain gauge scores only.
            return
        require(
            frame.location_id.eq(row.location_id).all()
            and pd.DatetimeIndex(frame.time).equals(CLOCK[cut]),
            row.gauge,
        )
        np.testing.assert_allclose(
            frame.observed_m3s, obs, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        q = frame.predicted_m3s.to_numpy()
        require(np.isfinite(q).all(), row.gauge)
        y, q = obs[mask], q[mask]
        sse = np.sum((q - y) ** 2)
        scores = [
            1 - sse / np.sum((y - y.mean()) ** 2),
            100 * (q.sum() / y.sum() - 1),
            np.sqrt(sse / len(y)),
        ]
        np.testing.assert_allclose(
            scores, [row.nse, row.volume_bias_pct, row.rmse_m3s], rtol=1e-10, atol=1e-10
        )
        if row.gauge in targets:
            np.testing.assert_allclose(
                [y.max(), q.max(), frame.balance_m3.abs().max()],
                [row.observed_peak_m3s, row.predicted_peak_m3s, row.max_abs_balance_m3],
                rtol=1e-12,
            )

    train = set(stations[stations.role == "train"].gauge)
    targets = set(stations[stations.role == "reserve"].gauge)
    require(
        len(sources) == 2 * len(PASSES) * len(train)
        and len(reserve) == len(targets) * len(PERIODS)
        and set(sources.gauge) == train
        and set(reserve.gauge) == targets,
        "Wrong gauge labels",
    )
    for epoch, number in enumerate(PASSES, 1):
        series = read(RUN / f"epoch-{epoch:03}/validation_predictions.csv")
        by_location = dict(iter(series.groupby("location_id")))
        require(len(by_location) == len(train), "Validation stations")
        for period in ("train", "validation"):
            group = sources[(sources.pass_count == number) & (sources.period == period)]
            require(len(group) == group.gauge.nunique() == len(train), period)
            for row in group.itertuples():
                verify(
                    row,
                    by_location[row.location_id] if period == "validation" else None,
                )
    for gauge, group in reserve.groupby("gauge"):
        require(tuple(group.period) == PERIODS, gauge)
        series = read(HOLD / f"{gauge}.csv")
        for row in group.itertuples():
            verify(
                row,
                series if row.period == "full" else series[series.phase == row.period],
            )


def check_selection(results):
    summary = results["source_summary"]
    validation = summary[summary.period == "validation"]
    ranked = validation.sort_values(
        ["passed", "median_nse", "median_abs_bias_pct", "pass_count"],
        ascending=[False, False, True, True],
    )
    selected = ranked.iloc[0]
    best = load(RUN / "best.json")
    require(
        best["epoch"] == 3 and best["passed_gauges"] == selected.passed,
        "Wrong source replay or pass count",
    )
    require(
        selected.pass_count
        == load(RUN / "handoff.json")["pass_count"]
        == PASSES[best["epoch"] - 1]
        == 14,
        "Selected checkpoint",
    )
    history = read(RUN / "history.csv").set_index("pass_count")
    for row in summary.itertuples():
        prefix = "frozen_train_" if row.period == "train" else ""
        cols = ["median_nse", "median_abs_bias_pct", "median_bias_pct", "passed_gauges"]
        recorded = history.loc[row.pass_count, [prefix + k for k in cols]]
        np.testing.assert_allclose(
            recorded.astype(float),
            [row.median_nse, row.median_abs_bias_pct, row.median_bias_pct, row.passed],
            rtol=1e-12,
        )
    cols = ["basins", "median_nse", "median_abs_bias_pct", "passed"]
    reference = read(HOLD / "summary.csv").set_index("period")
    computed = results["holdout_summary"].set_index("period")
    np.testing.assert_allclose(
        computed[cols], reference.loc[computed.index, cols], rtol=1e-12
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Recalculate summaries from the two portable station tables",
    )
    if parser.parse_args().tables_only:
        results = tables(read(HERE / "sources.csv"), read(HERE / "holdout.csv"))
        for name, frame in results.items():
            if name not in ("sources", "holdout"):
                pd.testing.assert_frame_equal(
                    frame, read(HERE / f"{name}.csv"), rtol=1e-10, atol=1e-10
                )
        print("All summary and bootstrap tables match the station records.")
        return
    stations = read(REGISTRY).rename(columns={"outlet": "location_id"})
    check_provenance(stations)
    sources, reserve = metrics(stations)
    check_hourly(stations, sources, reserve)
    results = tables(sources, reserve)
    check_selection(results)
    for name, frame in results.items():
        frame.to_csv(HERE / f"{name}.csv", index=False, float_format="%.12g")
    print("Verified 180 source validation records and 80 reserve gauge-period records.")
    print(results["bootstrap"].to_string(index=False))


if __name__ == "__main__":
    main()
