"""Quantify local phase errors and repeat the projection and nonlinear routing."""

import argparse
import json
from dataclasses import asdict
from time import monotonic

import mc
import numpy as np
import pandas as pd
import torch
from serial_channel import route
from signals import describe, lag, match_peaks, relative_shape
from timing_data import (
    CUTS,
    END,
    EXPERIMENT,
    HERE,
    REAL_CUT,
    SOURCES,
    checksum,
    folder,
    infer,
    load_weights,
    metrics,
    parts,
    projected,
    read,
)


def real_paths(models, number):
    assert len(models) == 2 and number > 0
    config = []
    paths = []
    for name, expected in zip(models, ("identity", "layers")):
        trial = EXPERIMENT / name
        info = json.loads((trial / "config.json").read_text())
        assert tuple(info["source"]) == SOURCES and info["clock"] == "decade"
        assert info["recipe"].pop("timing") == expected and number in info["at"]
        config.append(info)
        paths.append(trial / f"pass{number}.pt")
    assert config[0] == config[1]
    return paths, config[0]["seed"]


def transfer(c, local):
    """Run the independent pinned t-route Muskingum-Cunge kernel at five minutes."""
    pars, _ = mc.parameters(c.gauge, asdict(c.network))
    x = local * (np.asarray(c.network.area_km2)[:, None] / 3.6)
    return mc.route(x, pars, c.network.downstream, 12)[0] / c.factor


def simulate(c, flows):
    """Use the same direct and routed series for every comparison."""
    result = {}
    checks = []
    for name, x in flows.items():
        proxy = projected(c, x)
        result[name] = {
            "local": x,
            "path": proxy,
            "direct": c.direct(x),
            "projection": c.direct(proxy),
        }
        if name == "truth":
            result[name]["nonlinear"] = c.outlet
        result[name]["mc5"] = transfer(c, x)
        if name == "truth":
            # Deliberate double traversal, first with hydraulic response kernels
            # then through the full nonlinear channel. It is a diagnostic control.
            doubled, audit = route(c.network, proxy)
            result[name]["twice"] = doubled
            label = "twice"
        else:
            result[name]["nonlinear"], audit = route(c.network, x)
            label = name
        checks.append(
            {
                "input": label,
                **audit,
                "local_sha256": checksum(x),
                "projection_sha256": checksum(result[name]["projection"]),
                "mc5_sha256": checksum(result[name]["mc5"]),
                "routed_sha256": checksum(
                    result[name]["twice" if name == "truth" else "nonlinear"]
                ),
            }
        )
    return result, checks


def trace(response, peaks, template, series, record, table, events, utc, radius):
    q = np.asarray(series, dtype=float)
    y = np.asarray(response, dtype=float)
    score, detail = describe(y, q, peaks, radius)
    if template is not None:
        coeff, dr, energy = relative_shape(y, template, q)
        score.update(shape_fraction=coeff, delta_r=dr, template_energy=energy)
    table.append({**record, **score})
    if events is not None:
        for details in detail:
            when = utc[details["hour"]]
            events.append(
                {**record, "utc": str(when.astype("datetime64[h]")), **details}
            )


def apparent_lag(c, j, local):
    """Nominal delay, averaging travel kernels by the actual layer volumes."""
    volumes = parts(local).sum(1)
    if volumes.sum() <= 0:
        return np.nan
    tau = c.taps[:, j] @ np.arange(c.taps.shape[2])
    return float(tau @ volumes / volumes.sum())


def evaluate(c, records, key, period, cut, radius, tables, events):
    reference = "truth" if "truth" in records else "layers"
    base = records[reference]
    utc = c.utc[cut]
    row = {**key, "period": period, "radius": radius}
    for i, divide in enumerate(c.network.divide_ids):
        y = base["local"][i, cut].astype(float)
        h = base["path"][i, cut]
        peaks = match_peaks(y, radius)
        if y.std() == 0 or y.sum() == 0:
            continue
        for method, x in (
            ("identity", records["identity"]["local"][i, cut]),
            ("layers", records["layers"]["local"][i, cut]),
            ("path", h),
        ):
            if method == reference:
                continue
            info = {
                **row,
                "level": "divide",
                "reference": reference,
                "divide": divide,
                "method": method,
                "nominal_delay_h": apparent_lag(c, i, y),
            }
            trace(y, peaks, h, x, info, tables, events, utc, radius)
    y = base["direct"][cut]
    h = base["nonlinear"][cut]
    peaks = match_peaks(y, radius)
    for method, x in (
        ("identity", records["identity"]["direct"]),
        ("layers", records["layers"]["direct"]),
        ("path", base["nonlinear"]),
        ("projection", base["projection"]),
    ):
        if method == reference:
            continue
        info = {
            **row,
            "level": "pooled",
            "reference": reference,
            "divide": "",
            "method": method,
        }
        trace(y, peaks, h, x[cut], info, tables, events, utc, radius)
    gauge = c.outlet[cut]
    peaks = match_peaks(gauge, radius)
    for method, variants in records.items():
        for variant, x in variants.items():
            if variant in {"local", "path"} or (
                method == "truth" and variant == "nonlinear"
            ):
                continue
            info = {
                **row,
                "level": "outlet",
                "reference": "observed" if reference == "layers" else "simulated",
                "divide": "",
                "method": f"{method}_{variant}",
            }
            trace(gauge, peaks, None, x[cut], info, tables, events, utc, radius)


def alignment_diagnostic(c, records, seed_info):
    """Apply an integer shift learned in the first block to the next block.

    Uses retrospective alignment as an attribution test only. This would
    require future values to bring delayed outputs forward operationally.
    """
    for method, results in records.items():
        for channel, x in results.items():
            if channel in ("local", "path") or (
                method == "truth" and channel == "nonlinear"
            ):
                continue
            for level, ref in (
                ("outlet", c.outlet),
                ("pooled", records["truth"]["direct"]),
            ):
                if level == "pooled" and (channel != "direct" or method == "truth"):
                    continue
                shift, _, _ = lag(ref[CUTS["fit"]], x[CUTS["fit"]])
                assert np.isfinite(shift) and abs(shift) < 48
                for period, cut in CUTS.items():
                    y = ref[cut][48:-48]
                    sample = x[cut]
                    unshifted = sample[48:-48]
                    changed = sample[48 + shift : len(sample) - 48 + shift]
                    before = metrics(y, unshifted)["nse"]
                    after = metrics(y, changed)["nse"]
                    amp_ratio = unshifted.std() / y.std()
                    mean_error = (unshifted.mean() - y.mean()) / y.std()
                    corr = np.corrcoef(y, unshifted)[0, 1]
                    components = (
                        mean_error**2,
                        (amp_ratio - 1) ** 2,
                        2 * amp_ratio * (1 - corr),
                    )
                    assert abs(sum(components) - (1 - before)) < 1e-8
                    yield {
                        **seed_info,
                        "period": period,
                        "level": level,
                        "method": method,
                        "channel": channel,
                        "offset_fit_h": shift,
                        "nse_before": before,
                        "nse_aligned": after,
                        "gain": after - before,
                        "mean_term": components[0],
                        "amplitude_term": components[1],
                        "correlation_term": components[2],
                        "sd_ratio": amp_ratio,
                        "correlation": corr,
                    }


def compare_real(c, study, model, path, k):
    """Check the real source-only training scores and any existing hourly reconstruction."""
    cut = REAL_CUT
    archive = path.parent / "screen.csv"
    df = pd.read_csv(archive, dtype={"gauge": str})
    entry = df[(df.gauge == c.gauge) & (df.period == "fit") & (df.pass_count == k)]
    assert len(entry) == 1
    record = entry.iloc[0]
    applied = metrics(c.outlet[cut], study["projection"][cut])
    out = {
        "trial": path.parent.name,
        "gauge": c.gauge,
        "digest": model.digest().hex(),
        "fit_nse_diff": abs(record.nse - applied["nse"]),
        "fit_bias_diff_pp": abs(record.bias - applied["bias_pct"]),
    }
    saved = path.parent / f"external{k}" / f"{c.gauge}.npz"
    if saved.is_file():
        with np.load(saved) as f:
            assert str(f["digest"]) == model.digest().hex()
            np.testing.assert_array_equal(f["divides"], c.network.divide_ids)
            assert f["split"].item() == cut.stop
            diff = f["local"][:, : cut.stop].astype(float) - study["local"]
            dm = f["q"][: cut.stop] / c.factor - study["mc5"]
            out.update(
                local_max_abs_mm_h=np.abs(diff).max(),
                local_rms_mm_h=np.mean(diff**2) ** 0.5,
                mc_max_abs_mm_h=np.abs(dm).max(),
            )
    return out


def main(args):
    torch.set_num_threads(1)
    real = args.scenario == "real"
    k = args.checkpoint
    seed = args.seed
    if real:
        paths, seed = real_paths(args.models, k)
        split = REAL_CUT.stop
    else:
        paths = [
            folder(args.scenario) / f"{kind}_{seed}_{k}.pt"
            for kind in ("identity", "layers")
        ]
        split = END
    tag = f"{args.scenario}_{seed}_{k}"
    cases = read(args.scenario)
    models = [load_weights(p) for p in paths]
    for key in ("input_mean", "input_std", "output_mean", "output_std"):
        torch.testing.assert_close(
            getattr(models[0], key), getattr(models[1], key), rtol=0, atol=0
        )
    start = monotonic()
    all_predictions = []
    for m in models:
        all_predictions.append(infer(cases, m, split))
        print(
            "inference",
            tag,
            m.digest().hex(),
            round(monotonic() - start, 1),
            flush=True,
        )
    tables, events, balance, checks = [], [], [], []
    alignment = []
    for i, c in enumerate(cases):
        seed_info = {
            "scenario": args.scenario,
            "seed": seed,
            "pass_count": k,
            "gauge": c.gauge,
        }
        flows = {
            method: values[i]
            for method, values in zip(("identity", "layers"), all_predictions)
        }
        if not real:
            flows["truth"] = c.truth
        records, log = simulate(c, flows)
        balance.extend({**seed_info, **r} for r in log)
        if real:
            for name, m, p in zip(("identity", "layers"), models, paths):
                checks.append(compare_real(c, records[name], m, p, k))
        if not real:
            alignment.extend(alignment_diagnostic(c, records, seed_info))
        for period, cut in ({"fit": REAL_CUT} if real else CUTS).items():
            evaluate(c, records, seed_info, period, cut, 36, tables, events)
        print("done", c.gauge, round(monotonic() - start, 1), flush=True)
    if not real and args.scenario == "replicated" and k == 100 and seed == 101:
        pd.concat([c.geometry() for c in cases]).to_csv(
            HERE / "paths.csv", index=False, float_format="%.10g"
        )
    for name, records in (
        ("timing", tables),
        ("events", events),
        ("hydraulics", balance),
        ("checks", checks),
        ("alignment", alignment),
    ):
        if not records:
            continue
        output = pd.DataFrame(records)
        zipped = name == "events"
        suffix = ".csv.gz" if zipped else ".csv"
        compression = {"method": "gzip", "mtime": 0} if zipped else None
        output.to_csv(
            HERE / f"{tag}_{name}{suffix}",
            index=False,
            float_format="%.10g",
            compression=compression,
        )
    if checks:
        print(pd.DataFrame(checks).select_dtypes("number").max())
    stats = (
        pd.DataFrame(tables)
        .groupby(["period", "level", "method"])[
            ["nse", "flow_lag_h", "peak_lag_h", "peak_ratio", "shape_fraction"]
        ]
        .median()
    )
    print(stats.round(3).to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenario", choices=["replicated", "spatial", "real"])
    cli.add_argument("--seed", type=int, default=101)
    cli.add_argument("--checkpoint", type=int, default=100)
    cli.add_argument("--models", nargs=2)
    main(cli.parse_args())
