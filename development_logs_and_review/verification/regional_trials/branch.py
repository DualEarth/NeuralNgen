"""Check the previously unused Horse Creek interior at frozen terminal weights.

Use both clocks of the second development panel. The internal gauge supplies
no fitting or selection labels. Match the v10 dates for all branch scores.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain

import numpy as np
import pandas as pd
import torch
from diagnose import PERIODS, score
from independent import predict, restore
from nested import DOWN, FOLDER, MODES, UP, source
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN, log, save
from serial_channel import SOURCE, kernel, route

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR


def simulate(args):
    network, gauge, key, local, factor, clock, mode = args
    cache = OUT / "branch" / f"{clock}_{mode}.npz"
    checksum = hashlib.sha256(local.tobytes() + SOURCE.read_bytes()).hexdigest()
    if not cache.exists():
        branch = []

        def observe(flow):
            branch.append(flow[:, gauge.faces].sum(1))

        q, audit = route(network, local, proposal_factor=factor, observe_faces=observe)
        values = np.stack([np.concatenate(branch), q * sum(network.area_km2) / 3.6])
        save(cache, checkpoint=key, values=values, checksum=checksum, **audit)
        log("computed", clock, mode)
    with np.load(cache) as f:
        assert f["checkpoint"] == key and float(f["proposal_factor"]) == factor
        assert f["checksum"] == checksum
        result = f["values"][:, -PERIODS["validation"].stop :]
    if clock == "v10":
        # The last three pairs of archived interior/exterior CUDA solves.
        k = MODES.index(mode) - len(MODES)
        ref = np.load(FOLDER / "channel.npy")[k]
        np.testing.assert_allclose(result, ref, rtol=1e-9, atol=1e-9)
    return clock, mode, result


def forcings(w, mask, uniform, branch):
    """Causal hourly interventions using weather only, all fields in model units."""
    same = uniform.expand(len(w), -1, -1)
    full = same.clone()
    full[mask] = branch
    yield "upstream_weather", full
    upper = same.clone()
    upper[mask, :, 0] = branch[:, 0]
    yield "upstream_rain", upper
    control = same.clone()
    control[:, :, 0] = w @ upper[:, :, 0]
    yield "uniform_adjusted_rain", control
    temps = same.clone()
    temps[mask, :, 1] = branch[:, 1]
    yield "upstream_temperature", temps
    # Redistribute rainfall only. The upper depth cannot exceed the total
    # hourly precipitation available in the contributing basin.
    ratio = w[mask].sum()
    assert 0 < ratio < 1
    total = uniform[:, 0]
    target = torch.minimum(branch[:, 0], total / ratio)
    other = ((total - ratio * target) / (1 - ratio)).clamp_min(0)
    exact = same.clone()
    exact[mask, :, 0] = target
    exact[~mask, :, 0] = other
    torch.testing.assert_close(w @ exact[:, :, 0], total, atol=1e-12, rtol=1e-12)
    assert (exact[:, :, 0] >= 0).all()
    yield "fixed_hourly_volume", exact


def exposure(weights, upper, met, obs):
    rows = []
    for phase, cut in PERIODS.items():
        base = obs[cut, 0]
        sun = met[:, cut, 0]
        basin = weights @ sun
        move = weights @ ((sun - base).abs().sum(1))
        rows.append(
            {
                "period": phase,
                "fraction": float(weights[upper].sum()),
                "base_mm": float(base.sum()),
                "total_mm": float(basin.sum()),
                "branch_mm": float(sun[upper][0].sum()),
                "max_change_mm": float((basin - base).abs().max()),
                "mean_abs_change_mm": float((basin - base).abs().mean()),
                "relocated_pct": float(
                    50 * (move - (basin - base).abs().sum()) / base.sum()
                ),
            }
        )
    return rows


def tasks(records):
    manifest = json.loads(PLAN.read_text())
    assert DOWN in PANELS["confirm"][0] and UP not in sum(PANELS["confirm"], ())
    s, nested, weights, head, _ = source()
    n = s.validation.stop
    branch = nested.gauges[0]
    mask = weights[0] > 0
    net = s.domain.network
    for mode in MODES:
        with np.load(FOLDER / f"3_{mode}.npz") as f:
            yield net, branch, str(f["digest"]), f["depth"], 1.0, "v10", mode
    for clock, last in [("short", 51), ("decade", 14)]:
        name = f"confirm_{clock}_carried_101_{last}"
        path = OUT / name
        assert (path / "done").is_file()
        model = restore(path / f"pass{last}.pt")
        study, _ = panel_case(manifest["train"][DOWN], DOWN, clock)
        assert net.divide_ids == study.domain.network.divide_ids
        end = study.validation.stop
        assert study.domain.times[end - n : end].equals(head.times)
        np.testing.assert_array_equal(
            study.observed[0, end - n : end], s.observed[0, :n]
        )
        local = predict(study, model).astype(float)
        avg = weights[1:].numpy() @ local
        uniform = np.broadcast_to(avg, local.shape)
        fields = {"distributed": local, "uniform_depth": uniform}
        original = study.domain.forcing[0, end - n : end]
        for mode, met in forcings(weights[1], mask, original, head.forcing(1)[0]):
            x = study.domain.forcing.clone()
            x[:, end - n : end] = met
            modified = replace(study, domain=replace(study.domain, forcing=x))
            change = predict(modified, model).astype(float)
            np.testing.assert_array_equal(change[:, : end - n], local[:, : end - n])
            if mode.startswith("upstream"):
                np.testing.assert_array_equal(change[~mask], local[~mask])
            fields[mode] = change
            if clock == "decade":
                records.extend(
                    {"mode": mode, **row}
                    for row in exposure(weights[1], mask, met, original)
                )
        for mode, depths in fields.items():
            yield (
                net,
                branch,
                model.digest().hex(),
                depths,
                TRAINING_CFL_FACTOR,
                clock,
                mode,
            )


def scores(case, nested):
    clock, mode, flows = case
    for name, period in PERIODS.items():
        for i, g in enumerate((UP, DOWN)):
            metrics = score(nested.observed[i, period].numpy(), flows[i, period])
            yield {"gauge": g, "clock": clock, "mode": mode, "period": name, **metrics}


def main():
    torch.set_num_threads(1)
    kernel()
    records = []
    _, nested, _, _, _ = source()
    with ThreadPoolExecutor(max_workers=4) as pool:
        replays = pool.map(simulate, tasks(records))
        df = pd.DataFrame(chain.from_iterable(scores(c, nested) for c in replays))
    assert len(df) == 68 and len(records) == 10
    pd.DataFrame(records).to_csv(
        HERE / "branch_forcings.csv", index=False, float_format="%.10g"
    )
    df.to_csv(HERE / "branch.csv", index=False, float_format="%.10g")
    print(
        df[df.period == "validation"][
            ["gauge", "clock", "mode", "valid", "nse", "bias_pct", "lag_h"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
