"""Exercise every source update at fixed initialization. No parameter changes.

The actual production window loop carries recurrent state and calls backward.
A recorder takes the place of Adam and never touches any model parameter. All
weather and observed labels end before temporal testing. Spatial targets are
absent. A positive count measures access to a derivative, not a good forecast.
"""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from owp_regional import RegionalStudy, recipe
from panels import HERE, OUT
from preflight import compile_panel, prepare
from replay import log

from neuralngen.distributed import training as tr


class Recorder:
    """The optimizer interface with no optimizer and no parameter writes."""

    def __init__(self, panel, model):
        self.param_groups = [{}]
        self.model = model
        self.panel = panel
        self.start = monotonic()
        self.first = torch.zeros(
            len(panel.attributes), dtype=torch.long, device=panel.attributes.device
        )
        self.windows = []
        self.curves = []

    def zero_grad(self, *, set_to_none):
        self.model.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        k = len(self.windows) + 1
        audit = self.panel.audit
        available = audit.active > 0
        self.first.masked_fill_((self.first == 0) & available, k)
        self.windows.append(available.sum())
        if k <= 4:
            self.curves.append((int(audit.active.sum()), int(audit.sensitive.sum())))
        if k % 50 == 0 or k == len(self.panel.windows):
            log(
                "window",
                k,
                "divides reached",
                int(self.windows[-1]),
                "seconds",
                round(monotonic() - self.start, 2),
            )


def main():
    torch.set_num_threads(1)
    data = prepare()
    assert all(
        (OUT / "setup" / f"{s.camels_source['gauge_id']}.pt").exists() for s in data
    )
    torch.manual_seed(tr.SEED)
    region = RegionalStudy(data, device="cuda", response_recipe=recipe())
    region.local.network.dropout.p = recipe()["dropout"]
    region.prepare_routing(required=str(region.device))
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        panel = compile_panel(region, "cuda")
        model = region.local
        before = model.digest()
        assert len(panel.windows) == 522 and all(y is not None for y in panel.labels)
        recorder = Recorder(panel, model)
        row = panel.fit_pass(model, recorder, 1)
        assert before == model.digest() and len(recorder.windows) == len(panel.windows)
        row["model_sha256"] = before.hex()
        row["backward_windows"] = row.pop("updates")
        row["optimizer_updates"] = 0
        row["peak_mb"] = torch.cuda.max_memory_allocated() / 1e6
        out = panel.audit.table(data)
        out["first_active_window"] = recorder.first.cpu().numpy()
        assert len(out) == 2348 and out.divide_id.is_unique
        expected, first = [], []
        for s in data:
            observed = np.array(
                [bool(s.observed[:, w].isfinite().any()) for w in panel.windows]
            )
            expected.extend([int(observed.sum())] * len(s.domain.network))
            first.extend([int(np.flatnonzero(observed)[0]) + 1] * len(s.domain.network))
        np.testing.assert_array_equal(out.observed_windows, expected)
        out["first_observed_window"] = first
        assert (
            (out.first_active_window == 0)
            | (out.first_active_window >= out.first_observed_window)
        ).all()
        assert (out.observed_windows >= out.signal_windows).all()
        assert (out.signal_windows >= out.positive_signal_windows).all()
        head = pd.read_csv(HERE / "preflight_cuda.csv")
        early = np.diff(np.array([(0, 0)] + recorder.curves), axis=0)
        np.testing.assert_array_equal(
            early, head[["through_active_head", "rate_signal"]]
        )
        tr._write_csv(HERE / "whole_summary.csv", pd.DataFrame([row]))
        tr._write_csv(HERE / "whole_divides.csv", out)
        windows = pd.DataFrame(
            {
                "window": np.arange(1, len(panel.windows) + 1),
                "first_target": [data[0].domain.times[s.start] for s in panel.windows],
                "last_target": [
                    data[0].domain.times[s.stop - 1] for s in panel.windows
                ],
                "active_to_date": torch.stack(recorder.windows).cpu().numpy(),
            }
        )
        tr._write_csv(HERE / "whole_calendar.csv", windows)
        log(row)
        log(
            "worst cumulative support",
            out.positive_signal_windows.min(),
            "latest first",
            out.first_active_window.max(),
        )
        log(
            out[out.gauge_id == "08050800"][
                [
                    "first_observed_window",
                    "first_active_window",
                    "positive_signal_windows",
                ]
            ]
            .describe()
            .to_string()
        )


if __name__ == "__main__":
    main()
