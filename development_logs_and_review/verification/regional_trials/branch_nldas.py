"""Preserve each hour's rainfall in controlled Horse Creek comparisons."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain

import numpy as np
import pandas as pd
import torch
from branch import exposure, scores, simulate
from independent import predict, restore
from nested import DOWN, UP, source
from owp_archive import _alternate
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN
from serial_channel import kernel

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def weather(w, mask, aorc, h):
    nc = h.data_dir / "hourly" / "usgs-streamflow-nldas_hourly.nc"
    lower, upper = (
        torch.tensor(
            _alternate(nc, g, h.times).total_precipitation.to_numpy(dtype=float)
        )
        for g in (DOWN, UP)
    )
    assert torch.isfinite(lower).all() and lower.min() >= 0
    assert torch.isfinite(upper).all() and upper.min() >= 0
    fraction = w[mask].sum()
    mean = lower.expand(len(w), -1)
    split = mean.clone()
    branch = torch.minimum(upper, lower / fraction)
    split[mask] = branch
    split[~mask] = ((lower - fraction * branch) / (1 - fraction)).clamp_min(0)
    yield "nldas_mean", lower, mean
    yield "nldas_split", lower, split
    # Where NLDAS contains precipitation, divide AORC according to the
    # NLDAS fractions. Uniform rain remains the only information elsewhere.
    adjusted = aorc.expand(len(w), -1).clone()
    active = lower > 0
    adjusted[:, active] = split[:, active] / lower[active] * aorc[active]
    yield "aorc_split", aorc, adjusted


def tasks(log):
    path = json.loads(PLAN.read_text())["train"][DOWN]
    assert DOWN in PANELS["confirm"][0] and UP not in sum(PANELS["confirm"], ())
    s, b, weights, h, _ = source()
    mask = weights[0] > 0
    w = weights[1]
    branch = b.gauges[0]
    n = s.validation.stop
    first = s.validation.start
    for clock, last in [("short", 51), ("decade", 14)]:
        model = restore(OUT / f"confirm_{clock}_carried_101_{last}" / f"pass{last}.pt")
        study, _ = panel_case(path, DOWN, clock)
        net = study.domain.network
        assert net.divide_ids == s.domain.network.divide_ids
        end = study.validation.stop
        assert study.domain.times[end - n : end].equals(h.times)
        original = study.domain.forcing[0, end - n : end]
        for mode, total, rain in weather(w, mask, original[:, 0], h):
            assert torch.isfinite(rain).all() and rain.min() >= 0
            torch.testing.assert_close(w @ rain, total, rtol=1e-11, atol=1e-11)
            for start, tag in [(0, "from_2008"), (first, "from_2011")]:
                x = study.domain.forcing.clone()
                x[:, end - n + start : end, 0] = rain[:, start:]
                varied = replace(study, domain=replace(study.domain, forcing=x))
                local = predict(varied, model).astype(float)
                if clock == "decade" and not start:
                    matched = original.clone()
                    matched[:, 0] = total
                    log.extend(
                        {"mode": mode, **row}
                        for row in exposure(w, mask, x[:, end - n : end], matched)
                    )
                yield (
                    net,
                    branch,
                    model.digest().hex(),
                    local,
                    TRAINING_CFL_FACTOR,
                    clock,
                    mode + "_" + tag,
                )


def main():
    torch.set_num_threads(1)
    kernel()
    log = []
    _, nested, _, _, _ = source()
    with ThreadPoolExecutor(max_workers=3) as pool:
        replays = pool.map(simulate, tasks(log))
        df = pd.DataFrame(chain.from_iterable(scores(c, nested) for c in replays))
    assert len(df) == 48 and len(log) == 6
    # Alternatives beginning at validation share the exact same fitting history.
    ref = pd.read_csv(HERE / "branch.csv", dtype={"gauge": str})
    for r in df[
        (df.period == "fit") & df["mode"].str.endswith("from_2011")
    ].itertuples():
        d = ref[
            (ref.gauge == r.gauge)
            & (ref["mode"] == "distributed")
            & (ref.clock == r.clock)
            & (ref.period == "fit")
        ]
        assert len(d) == 1
        np.testing.assert_allclose(
            [r.nse, r.bias_pct], d[["nse", "bias_pct"]].values[0], rtol=1e-8, atol=1e-9
        )
    df.to_csv(HERE / "branch_nldas.csv", index=False, float_format="%.10g")
    pd.DataFrame(log).to_csv(
        HERE / "branch_nldas_forcing.csv", index=False, float_format="%.10g"
    )
    print(
        df[df.period == "validation"][
            ["gauge", "clock", "mode", "nse", "bias_pct", "lag_h"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
