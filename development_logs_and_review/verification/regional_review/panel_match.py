"""Cross-check the research driver and the proposed production optimizer on CPU.

A short prefix of the actual development pilot tests alignment with no fitting
at the 26 external holdouts. Remove all labels for the third week to exercise an
unobserved boundary. Keep the full training normalization and clock throughout.
"""

import json
from dataclasses import replace
from pathlib import Path

import owp_regional as reg
import pandas as pd
import torch
from panels import PANELS, PLAN, Arrays, panel_case
from search import Trial, batches, initialize, one_pass, projection

from neuralngen.distributed import training as tr

HERE = Path(__file__).resolve().parent
STEPS = 8


class EndPrefix(Exception):
    pass


def collect(model, fit):
    log = []
    optim = torch.optim.Adam(model.parameters(), lr=reg.RATE)

    def record(opt, args, kwargs):
        params = list(model.parameters())
        grad = torch.cat([p.grad.view(-1) for p in params])
        theta = torch.cat([p.detach().view(-1) for p in params])
        m = torch.cat([opt.state[p]["exp_avg"].view(-1) for p in params])
        v = torch.cat([opt.state[p]["exp_avg_sq"].view(-1) for p in params])
        log.append((grad, theta, m, v, torch.get_rng_state()))
        if len(log) == STEPS:
            raise EndPrefix

    hook = optim.register_step_post_hook(record)
    try:
        fit(optim)
    except EndPrefix:
        pass
    finally:
        hook.remove()
    assert len(log) == STEPS
    return log


def main():
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_text())
    gauges = PANELS["pilot"][0]
    assert set(gauges) <= plan["train"].keys()
    assert not set(gauges) & plan["holdout"].keys()
    pairs = [panel_case(plan["train"][g], g, "decade") for g in gauges]
    study = []
    for s, _ in pairs:
        y = s.observed.clone()
        y[:, tr._training_windows(s.train)[2]] = torch.nan
        study.append(replace(s, observed=y))
    curves = torch.cat([t for _, t in pairs], 1)
    torch.random.default_generator.manual_seed(tr.SEED)
    regdata = reg.RegionalStudy(study, response_recipe=reg.recipe())
    panel = reg.Panel(regdata, curves)
    assert panel.labels[2] is None and len(panel.windows) == 522
    model = regdata.local
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    expected = collect(model, lambda o: panel.fit_pass(model, o, 1))

    torch.random.default_generator.manual_seed(tr.SEED)
    arrays = Arrays(study, curves, "cpu")
    recipe = Trial(
        rate=reg.RATE,
        offset=reg.OFFSET,
        prior=reg.CONTEXT,
        drop=model.network.dropout.p,
    )
    learner = initialize(arrays, recipe, "cpu")
    for k, tensor in learner.state_dict().items():
        assert torch.equal(initial[k], tensor)
    op = projection(arrays, recipe.timing)
    batch = batches(arrays, recipe, learner)
    assert torch.equal(panel.counts, batch[1])
    assert torch.equal(panel.scale, batch[2])
    rng = torch.Generator().manual_seed(tr.SEED + 701)
    observed = collect(
        learner, lambda o: one_pass(arrays, recipe, learner, op, batch, o, rng)
    )
    names = ["grad", "weights", "mom1", "mom2", "rng"]
    rows = []
    for j, (left, right) in enumerate(zip(expected, observed), 1):
        w = j + int(j > 2)
        cut = panel.windows[w - 1]
        row = {
            "update": j,
            "window": w,
            "hours": cut.stop - cut.start,
            "labels": int(panel.labels[w - 1].isfinite().sum()),
            "gradient_norm": float(left[0].norm()),
            "bias_offset": reg.OFFSET,
            "drop": model.network.dropout.p,
            "weights": left[1].numel(),
        }
        row.update(
            {
                f"max_delta_{name}": (a.double() - b.double()).abs().max().item()
                for name, a, b in zip(names, left, right)
            }
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    assert (frame.filter(like="max_delta") == 0).all().all()
    frame.to_csv(HERE / "panel_match.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
