"""Control weather and terrain, then swap recurrent states of two neighboring sites."""

from argparse import ArgumentParser
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from inventory import (
    CACHE,
    FIT,
    HERE,
    LABELS,
    N_FIT,
    N_VAL,
    ROOT,
    WARM,
    YEAR,
    frozen,
    panels,
)

GAUGE = "11473900"
FOCUS = "cat-3309901"
VAL = WARM + N_FIT
STOP = VAL + N_VAL
DATES = pd.date_range("2008-12-01", periods=STOP, freq="h")
BRANCH = 0.30  # Diagnostic cutoff, mm/h. No effect on inputs or predictions.


def describe(flow, weather, attrs, start, group, name, epoch):
    """Describe the full validation hydrograph and final duration above 0.3 mm/h."""
    q = np.asarray(flow, dtype=float)
    p = np.asarray(weather[:, 0], dtype=float)
    assert len(q) == STOP - start and start <= VAL and len(q) == len(p)
    z = q[-N_VAL:]
    # First hour of the final uninterrupted spell of daily means above the cutoff.
    failed_days = np.flatnonzero(q.reshape(-1, 24).mean(1) < BRANCH)
    day_start = start if len(failed_days) == 0 else start + (failed_days[-1] + 1) * 24
    failed = np.flatnonzero(q < BRANCH)
    onset = start if len(failed) == 0 else start + failed[-1] + 1
    return {
        "pass_count": LABELS[epoch],
        "family": group,
        "case": name,
        "elev_m": float(attrs[0]),
        "slope_m_km": float(attrs[1]),
        "start": str(DATES[start]),
        "above_03_since": str(DATES[onset]) if onset < STOP else None,
        "daily_above_03_since": str(DATES[day_start]) if day_start < STOP else None,
        "end_days_above_03": (STOP - onset) / 24,
        "p_mm": p[-N_VAL:].sum(),
        "runoff_mm": z.sum(),
        "ratio": z.sum() / p[-N_VAL:].sum() if p[-N_VAL:].sum() > 0 else np.nan,
        "min_mm_h": z.min(),
        "median_mm_h": np.median(z),
        "max_mm_h": z.max(),
        "fraction_over_03": np.mean(z >= BRANCH),
    }


def advance(model, x, a, state=None):
    rows = []
    for start in range(0, x.size(1), 168):
        y, state = model(x[:, start : start + 168], a, state)
        rows.append(y)
    return torch.cat(rows, dim=1), state


def inputs(epoch):
    data = next(panels([GAUGE]))
    model = frozen(epoch)
    attrs = data["attributes"]
    i = data["divide"].index(FOCUS)
    distance = ((attrs - attrs[i]) / model.input_std[2:]).norm(dim=1)
    distance[i] = torch.inf
    j = int(distance.argmin())
    with np.load(ROOT / f"runs/regional_v11/e{epoch}/{GAUGE}_local.npz") as saved:
        assert saved["digest"].item() == model.digest().hex()
        assert saved["signature"].item() == data["signature"]
        assert saved["divide"].tolist() == data["divide"]
        y = saved["local"][[i, j]].copy()
        area = float(saved["area"]) * data["weights"][[i, j]]
    return model, data["weather"], attrs[[i, j]], [FOCUS, data["divide"][j]], area, y


def terrain(model, p, a, epoch):
    cases = {"base": a[0], "neighbor": a[1]}
    for dim, key in enumerate(("elevation", "slope")):
        for step in (-25, -10, -5, -1, -0.1, 0.1, 1, 5, 10, 25):
            attr = a[0].clone()
            attr[dim] += step
            cases[f"{key}_{step:+g}"] = attr
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        cases[f"toward_neighbor_{t}"] = torch.lerp(a[0], a[1], t)
    attrs = torch.stack(list(cases.values()))
    z, _ = advance(model, p[None].expand(len(cases), -1, -1), attrs)
    return [
        describe(q, p, v, 0, "terrain", k, epoch) for q, v, k in zip(z, attrs, cases)
    ]


def history(model, p, a, epoch):
    cases = {"base": p}
    for percent in (-20, -5, -1, 1, 5, 20):
        perturbed = p.clone()
        perturbed[WARM : WARM + YEAR, 0] *= 1 + percent / 100
        cases[f"2009_precip_{percent:+d}pct"] = perturbed
    for dt in (-1, -0.1, 0.1, 1):
        perturbed = p.clone()
        perturbed[WARM : WARM + YEAR, 1] += dt
        cases[f"2009_temp_{dt:+g}K"] = perturbed
    for n in (1, 15, 31, 90, 180, 365):
        cases[f"skip_{n}days"] = p[n * 24 :]
    cases["extra_2009"] = torch.cat([p[WARM : WARM + YEAR], p[WARM:]])
    cases["extra_dec_nov"] = torch.cat([p[:YEAR], p])
    # Align seasonal boundaries. Complete shorter histories at t=365 days after archive start.
    final = 365 * 24
    first = []
    for row in cases.values():
        prefix = len(row) - STOP + final
        if prefix:
            _, state = advance(model, row[:prefix][None], a[:1])
        else:
            state = (torch.zeros((1, 1, model.hidden_size)),) * 2
        first.append(state)
    initial = tuple(torch.cat(z, dim=1) for z in zip(*first))
    x = torch.stack([v[final - STOP :] for v in cases.values()])
    z, _ = advance(model, x, a[:1].expand(len(x), -1), initial)
    return [
        describe(q, w, a[0], final, "weather", k, epoch) for q, w, k in zip(z, x, cases)
    ]


def transplant(model, p, a, epoch):
    times = (
        "2009-12-01",
        "2010-01-01",
        "2010-02-01",
        "2010-03-01",
        "2010-07-01",
        "2011-01-01",
        "2011-10-01",
    )
    rows, state, start = [], None, 0
    for when in times:
        stop = DATES.get_loc(pd.Timestamp(when))
        _, state = advance(model, p[None, start:stop].expand(2, -1, -1), a, state)
        cases, initials, attrs, weather = [], [], [], []
        for target, describe_target in enumerate(("focus", "neighbor")):
            for source, origin in enumerate(("focus", "neighbor", "zero")):
                cases.append(f"{describe_target}_from_{origin}")
                attrs.append(a[target])
                initials.append(
                    tuple(
                        z[:, source : source + 1]
                        if source < 2
                        else torch.zeros_like(z[:, :1])
                        for z in state
                    )
                )
                weather.append(p[stop:])
        if stop == VAL:
            for source, origin in enumerate(("focus", "neighbor", "zero")):
                for fixed_temp in (False, True):
                    cases.append(
                        f"focus_from_{origin}_dry" + ("_288K" if fixed_temp else "")
                    )
                    attrs.append(a[0])
                    initials.append(
                        tuple(
                            z[:, source : source + 1]
                            if source < 2
                            else torch.zeros_like(z[:, :1])
                            for z in state
                        )
                    )
                    x = p[stop:].clone()
                    x[:, 0] = 0
                    if fixed_temp:
                        x[:, 1] = 288
                    weather.append(x)
        initial = tuple(torch.cat(z, dim=1) for z in zip(*initials))
        x = torch.stack(weather)
        z, end = advance(model, x, torch.stack(attrs), initial)
        for j, k in enumerate(cases):
            row = describe(z[j], x[j], attrs[j], stop, "transplant", k, epoch)
            for col, st in (("begin", initial), ("end", end)):
                row[f"{col}_cell_max_abs"] = float(st[1][0, j].abs().max())
                row[f"{col}_hidden_rms"] = float(st[0][0, j].square().mean().sqrt())
            row["last_30d_mm"] = float(z[j, -720:].sum())
            rows.append(row)
        start = stop
    return rows


def dry_season(epoch):
    model, p, a, ids, area, archive = inputs(epoch)
    print("source", epoch, ids, a.tolist(), area.tolist(), flush=True)
    rows = [
        describe(z, p, v, 0, "source", k, epoch) for z, v, k in zip(archive, a, ids)
    ]
    print(
        pd.DataFrame(rows)[
            ["case", "ratio", "min_mm_h", "median_mm_h", "above_03_since"]
        ].to_string(index=False),
        flush=True,
    )
    rows.extend(terrain(model, p, a, epoch))
    rows.extend(history(model, p, a, epoch))
    rows.extend(transplant(model, p, a, epoch))
    data = pd.DataFrame(rows)
    data.to_csv(CACHE / f"regime_{epoch}.csv", index=False)
    print(
        data.loc[
            data.start.eq("2011-10-01 00:00:00"),
            ["case", "ratio", "runoff_mm", "last_30d_mm"],
        ].to_string(index=False),
        flush=True,
    )
    return data


def deployment(epoch):
    from hourly_bmi import run_bmi

    _, p, a, ids, area, archive = inputs(epoch)
    out = []
    with TemporaryDirectory(dir=CACHE) as tmp:
        for index, name in enumerate(ids):
            q, _states = run_bmi(
                tmp,
                FIT / f"epoch-{epoch:03d}/config.yml",
                float(area[index]),
                a[index],
                p,
                {VAL, STOP},
            )
            row = describe(q, p, a[index], 0, "upstream_bmi", name, epoch)
            row["rms_difference"] = np.sqrt(np.mean((q - archive[index]) ** 2))
            row["max_difference"] = np.max(np.abs(q - archive[index]))
            out.append(row)
    data = pd.DataFrame(out)
    print(
        data[
            ["pass_count", "case", "ratio", "rms_difference", "max_difference"]
        ].to_string(index=False),
        flush=True,
    )
    return data


@torch.no_grad()
def run(epochs, bmi):
    torch.set_num_threads(1)
    method = deployment if bmi else dry_season
    out = HERE / ("regime_bmi.csv" if bmi else "regime.csv")
    series = [method(e) for e in epochs]
    pd.concat(series, ignore_index=True).to_csv(out, index=False, float_format="%.9g")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, nargs="+", default=[3, 1, 2])
    parser.add_argument("--bmi", action="store_true")
    args = parser.parse_args()
    run(args.epochs, args.bmi)
