"""Replay short, actual Adam steps and check the change on the same weeks.

A frozen no-dropout call before and after the update holds the entering h and c
fixed at the beginning of the preceding context. It recomputes all 336 context
hours and the target week with each set of weights. The test is conditional on
that incoming state and the training projection. It measures immediate changes
on the current targets, with no claim about generalization.
"""

import json
from pathlib import Path

import owp_regional as reg
import pandas as pd
import torch
from panels import PANELS, PLAN, panel_case

from neuralngen.distributed import training as tr

HERE = Path(__file__).resolve().parent
UPDATES = 52


class EndPrefix(Exception):
    pass


class TrackingPanel(reg.Panel):
    def __init__(self, region, curves):
        super().__init__(region, curves)
        self.records = []
        self.gauges = [s.camels_source["gauge_id"] for s in region.studies]
        self.steps = 0
        self.turn = -1
        self.model = region.local
        self.origins = region.first.domain.times

    def advance(self, model, cut, state, *, observe=None):
        self.turn += 1
        assert self.windows[self.turn] == cut and model.training
        self.cut, self.incoming = cut, state
        return super().advance(model, cut, state, observe=observe)

    @torch.no_grad()
    def score(self):
        stream = torch.get_rng_state()
        self.model.eval()
        q, _ = super().advance(self.model, self.cut, self.incoming)
        self.model.train()
        assert torch.equal(stream, torch.get_rng_state())
        y = self.labels[self.turn]
        valid = torch.isfinite(y)
        residual = (q - y).masked_fill(~valid, 0.0)
        # Keep exactly the relative weights used to train, with one common
        # factor for the number of windows and the number of stations.
        return (
            len(self.windows)
            / len(self.gauges)
            * ((residual / self.scale).square().sum(1) / self.counts[:, 0])
        )

    def before(self, optim, args, kwargs):
        self.left = self.score()

    def after(self, optim, args, kwargs):
        right = self.score()
        y = self.labels[self.turn]
        self.steps += 1
        for i, g in enumerate(self.gauges):
            labels = int(torch.isfinite(y[i]).sum())
            if labels:
                self.records.append(
                    {
                        "update": self.steps,
                        "gauge": g,
                        "utc": self.origins[self.cut.start].isoformat() + "Z",
                        "hours": labels,
                        "before": float(self.left[i]),
                        "after": float(right[i]),
                        "improved": float(self.left[i] - right[i]) > 1.0e-12,
                        "worsened": float(right[i] - self.left[i]) > 1.0e-12,
                        "drop": self.model.network.dropout.p,
                        "offset_mm_h": reg.OFFSET,
                    }
                )
        if self.steps % 10 == 0:
            print("updates", self.steps, flush=True)
        if self.steps == UPDATES:
            raise EndPrefix


def main():
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_text())
    gauges = PANELS["pilot"][0]
    assert set(gauges) <= plan["train"].keys()
    assert not set(gauges) & plan["holdout"].keys()
    pairs = [panel_case(plan["train"][g], g, "decade") for g in gauges]
    studies = [s for s, t in pairs]
    taps = torch.cat([t for s, t in pairs], 1)
    torch.random.default_generator.manual_seed(tr.SEED)
    region = reg.RegionalStudy(studies, response_recipe=reg.recipe())
    panel = TrackingPanel(region, taps)
    model = region.local
    opt = torch.optim.Adam(model.parameters())
    opt.register_step_pre_hook(panel.before)
    opt.register_step_post_hook(panel.after)
    try:
        panel.fit_pass(model, opt, 1)
    except EndPrefix:
        pass
    assert panel.steps == UPDATES
    rows = pd.DataFrame(panel.records)
    rows.to_csv(HERE / "one_step.csv", index=False, float_format="%.12g")
    week = rows.groupby("update").agg(
        {
            "before": "sum",
            "after": "sum",
            "improved": "sum",
            "worsened": "sum",
            "gauge": "size",
        }
    )
    print(week.describe().to_string())
    print(
        "all helped",
        (week.improved == week.gauge).sum(),
        "mixed",
        ((week.improved > 0) & (week.worsened > 0)).sum(),
        "total loss down",
        (week.after < week.before).sum(),
    )
    print(
        rows.groupby("gauge").agg(
            {
                "hours": "sum",
                "update": "size",
                "improved": "sum",
                "worsened": "sum",
                "before": "sum",
                "after": "sum",
            }
        )
    )


if __name__ == "__main__":
    main()
