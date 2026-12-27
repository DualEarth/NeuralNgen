"""Fixed-budget forward prediction on four historical years without reselection.

Fit eight development outlets up to September 2008 and freeze weights at the
prespecified final update. Scores in later years all use the same parameters.
Both histories receive a full year of warmup. The four development probe basins
never supply any target for fitting or tuning this diagnostic.
"""

import argparse
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from panels import HERE, OUT, Arrays, panel
from replay import log
from search import Trial, batches, initialize, one_pass, projection, rollout
from torch.optim import Adam

from neuralngen.distributed import training as tr
from neuralngen.distributed.travel import TravelProjection

YEARS = (2009, 2010, 2011, 2012)
HISTORIES = {
    "short": ("2005-01-01", "2006-01-01", 51),
    "extended": ("2000-10-01", "2001-10-01", 20),
}
RECORD = OUT / "hindcast"


def cut(study, history, source):
    clock = study.domain.times
    first, start, _ = HISTORIES[history]
    # Use common weather exposure for probes regardless of fitting length.
    if not source:
        first, start = "2005-01-01", "2006-01-01"
    i, a, b = clock.get_indexer(pd.to_datetime([first, start, "2008-10-01"]))
    assert 0 <= i < a < b
    t = study.test.start
    d = replace(study.domain, times=clock[i:], forcing=study.domain.forcing[:, i:])
    # Read exactly the same original gauge and UTC mask on all later dates.
    # Reconstruct the probe from the unmasked source archive only after fixing roles.
    y = study.observed[:, i:].clone()
    if not source:
        g = study.camels_source["gauge_id"]
        with np.load(OUT.parent / f"history/{g}.npz") as f:
            assert str(f["gauge"]) == g
            np.testing.assert_array_equal(f["time"][b:t], clock[b:t].values)
            y[0, b - i : t - i] = torch.from_numpy(f["observed"][b:t])
        y[:, : b - i] = torch.nan
    return replace(
        study,
        domain=d,
        observed=y,
        train=slice(a - i, b - i),
        validation=slice(b - i, t - i),
        test=slice(t - i, t - i + 1),
    )


def setup(history, device):
    a, b = panel("pilot", "decade")
    source = tuple(cut(s, history, True) for s in a[0])
    probes = tuple(cut(s, history, False) for s in b[0])
    for s in source + probes:
        assert s.domain.times[s.validation.start] == pd.Timestamp("2008-10-01")
        assert s.domain.times[s.validation.stop] == pd.Timestamp("2012-10-01")
        assert s.train.start in (8760, 8784)
    x = Arrays(source, a[1], device)
    y = Arrays(probes, b[1], device)
    assert y.observed[:, : y.validation.start].isnan().all()
    return x, y


def fit(a, seed, history, device):
    number = HISTORIES[history][2]
    record = RECORD / f"{history}_{seed}.pt"
    torch.manual_seed(seed)
    recipe = Trial()
    # Forbid late targets even if the fitter is subsequently changed.
    data = tuple(replace(s, observed=s.observed.clone()) for s in a.studies)
    for study in data:
        study.observed[:, study.validation.start :] = torch.nan
    train = Arrays(data, a.taps, device)
    model = initialize(train, recipe, device)
    if record.exists():
        model.load_state_dict(torch.load(record, weights_only=True, map_location="cpu"))
        return model
    batch = batches(train, recipe, model)
    op = projection(train, recipe.timing)
    optim = Adam(model.parameters())
    rng = torch.Generator().manual_seed(seed + 701)
    passes = []
    for k in range(1, number + 1):
        lr = recipe.rate * (
            0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (k - 1) / number))
        )
        for p in optim.param_groups:
            p["lr"] = lr
        row = one_pass(train, recipe, model, op, batch, optim, rng)
        passes.append({"pass_count": k, "rate": lr, **row})
        if k % 5 == 0 or k == number:
            log(history, seed, k, "of", number, round(row["loss"], 5))
    assert abs(sum(r["updates"] for r in passes) - 7320) <= 30
    tr._write_csv(record.with_suffix(".csv"), pd.DataFrame(passes))
    tr._save(record, {k: v.cpu() for k, v in model.state_dict().items()})
    return model


@torch.no_grad()
def forecast(model, a):
    local, _ = rollout(a, model)
    width = 2048 - a.taps.shape[-1] + 1
    op = TravelProjection(a.area, a.taps, width)
    forecasts = []
    for i in range(a.validation.start, a.end, width):
        n = min(width, a.end - i)
        forecasts.append(op(local[:, i + 1 - a.taps.shape[-1] : i + n], n))
    q = torch.cat(forecasts, 1).cpu().numpy()
    y = a.observed[:, a.validation].numpy()
    time = a.date[a.validation]
    for year in YEARS:
        idx = (time >= f"{year - 1}-10-01") & (time < f"{year}-10-01")
        assert idx.sum() == (8784 if year == 2012 else 8760)
        for g, obs, pred in zip(a.gauges, y, q):
            use = np.isfinite(obs) & idx
            m = obs[use]
            z = pred[use]
            assert m.var() > 0 and m.sum() > 0 and np.isfinite(z).all()
            e = z - m
            nse = 1 - (e @ e) / (len(m) * m.var())
            bias = 100 * e.sum() / m.sum()
            yield {
                "gauge": g,
                "year": year,
                "hours": len(m),
                "nse": nse,
                "bias_pct": bias,
                "passed": int(nse >= 0.5 and abs(bias) <= 25),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 211, 353])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    RECORD.mkdir(exist_ok=True)
    rows = []
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        for history in HISTORIES:
            a, b = setup(history, args.device)
            windows = tr._training_windows(a.train)
            log(history, a.train, len(windows), len(windows) * HISTORIES[history][2])
            if args.check:
                model = initialize(a, Trial(), args.device)
                assert len(list(forecast(model, b))) == 16
                continue
            for seed in args.seeds:
                model = fit(a, seed, history, args.device)
                for role, data in (("future", a), ("probe", b)):
                    rows.extend(
                        [
                            {**r, "seed": seed, "history": history, "role": role}
                            for r in forecast(model, data)
                        ]
                    )
    if args.check:
        return
    df = pd.DataFrame(rows)
    counts = df.groupby(["gauge", "year"]).hours.nunique()
    assert len(counts) == 48 and counts.eq(1).all()
    df.to_csv(HERE / "hindcast.csv", index=False, float_format="%.9g")
    table = df.groupby(["role", "year", "history"]).agg(
        scores=("gauge", "size"),
        passed=("passed", "sum"),
        median_nse=("nse", "median"),
        abs_bias=("bias_pct", lambda x: x.abs().median()),
    )
    table.to_csv(HERE / "hindcast_summary.csv", float_format="%.9g")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
