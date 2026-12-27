"""Compare production weather compression and signal monitoring to CPU pass 1."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from gate_audit import HERE, setup
from gate_fit import frozen, token
from owp_regional import Panel


def source(label):
    suffix = ".csv" if label == "scores" else ".csv.gz"
    return pd.read_csv(
        HERE / f"base_101_1_{label}{suffix}", dtype={"gauge": str, "divide": str}
    )


class Checked(Panel):
    def __init__(self, region, taps):
        super().__init__(region, taps)
        self.index = 0
        self.names = [s.camels_source["gauge_id"] for s in region.studies]
        self.rows = []
        self.steps = source("steps").set_index("week")
        self.ref = source("weekly").set_index(["week", "gauge"]).sort_index()
        self.begin = monotonic()
        assert len(self.weather) == 8 and len(self.attributes) == 116
        self.max_forcing = 0.0
        self.original = region.studies

    def forcing(self, cut):
        x = super().forcing(cut)
        # Compare the exact rows on every warm-up and fitting read.
        direct = torch.cat(
            [s.domain.forcing[:, : s.train.stop][:, cut] for s in self.original]
        )
        assert torch.equal(direct, x)
        self.max_forcing = max(self.max_forcing, float((direct - x).abs().max()))
        return x

    def advance(self, model, cut, state, *, observe=None):
        q, next_state = super().advance(model, cut, state, observe=observe)
        with torch.no_grad():
            y = self.labels[self.index]
            assert y is not None and cut == self.windows[self.index]
            self.index += 1
            error = (q - y).masked_fill(~y.isfinite(), 0) / self.scale
            value = (
                len(self.windows) * error.square().sum(1) / self.counts[:, 0] / len(y)
            )
            for j, gauge in enumerate(self.names):
                if y[j].isfinite().any():
                    prior = self.ref.loc[(self.index, gauge), "loss"]
                    actual = float(value[j])
                    np.testing.assert_allclose(actual, prior, rtol=1e-9, atol=1e-11)
                    self.rows.append(
                        {
                            "week": self.index,
                            "gauge": gauge,
                            "loss": actual,
                            "abs_delta": abs(actual - prior),
                        }
                    )
            np.testing.assert_allclose(
                float(value.sum()),
                self.steps.loc[self.index, "loss"],
                rtol=1e-9,
                atol=1e-11,
            )
        return q, next_state

    def verify(self, optim, args, kwargs):
        assert token() == int(self.steps.loc[self.index, "rng"])
        if self.index in (1, 2, 13, 52, 104, 156, 208, 260, 312, 364, 416, 468, 522):
            print(
                "verified",
                self.index,
                "seconds",
                round(monotonic() - self.begin, 1),
                flush=True,
            )


def main():
    torch.set_num_threads(1)
    pairs, model = setup(101)
    studies = tuple(s for s, _ in pairs)
    region = SimpleNamespace(
        studies=studies, first=studies[0], device=torch.device("cpu")
    )
    panel = Checked(region, torch.cat([k for _, k in pairs], dim=1))
    model.network.dropout.p = 0.1
    opt = torch.optim.Adam(model.parameters())
    handle = opt.register_step_post_hook(panel.verify)
    try:
        status = panel.fit_pass(model, opt, 1)
    finally:
        handle.remove()
    assert len(panel.rows) == len(panel.ref) == 3790
    assert panel.index == 522 == status["updates"]
    assert status["clipped"] == int((panel.steps.grad_norm > 1).sum())
    assert status["zero_gradient"] == int((panel.steps.grad_norm == 0).sum())
    np.testing.assert_allclose(status["mean_loss"], panel.steps.loss.mean(), rtol=1e-9)
    metrics = pd.DataFrame(panel.rows)
    validation = panel.audit.table(studies).rename(
        columns={"gauge_id": "gauge", "divide_id": "divide"}
    )
    previous = source("divides")
    comparison = validation.merge(
        previous, on=["gauge", "divide"], validate="one_to_one"
    )
    assert len(comparison) == 116
    assert (comparison.observed == comparison.observed_windows).all()
    np.testing.assert_allclose(
        comparison.observed_gauge_mm, comparison.depth, rtol=1e-9
    )
    comparison["exact_windows"] = comparison.observed - comparison.n_zero
    comparison["threshold_excluded_windows"] = (
        comparison.exact_windows - comparison.positive_signal_windows
    )
    comparison["threshold_excluded_mm"] = (
        comparison.gauge_mm_without_positive_signal - comparison.depth_zero
    )
    assert (comparison.threshold_excluded_windows >= 0).all()
    assert (comparison.threshold_excluded_mm >= -1e-4).all()
    comparison.to_csv(HERE / "signal_comparison.csv", index=False, float_format="%.12g")
    print(status, flush=True)
    scores = pd.DataFrame(frozen(model, panel, studies))
    ref = source("scores")
    final = ref.merge(
        scores, on=["gauge", "period"], validate="one_to_one", suffixes=("_old", "_new")
    )
    assert len(final) == 16
    diff = {}
    for k in ("nse", "bias", "passed", "loss"):
        a, b = final[k + "_old"], final[k + "_new"]
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11)
        diff["max_" + k + "_change"] = float((a - b).abs().max())
    a = comparison.area_fraction
    row = {
        "cached_rows": len(panel.weather),
        "divides": len(panel.attributes),
        "matched_updates": panel.index,
        "matched_gauge_weeks": len(metrics),
        "max_forcing_change": panel.max_forcing,
        "max_term_change": metrics.abs_delta.max(),
        "area_weighted_missing_pct": 100
        * (a @ comparison.gauge_mm_without_positive_signal)
        / (a @ comparison.observed_gauge_mm),
        "area_weighted_exact_pct": 100
        * (a @ comparison.depth_zero)
        / (a @ comparison.depth),
        "exact_windows": int(comparison.exact_windows.sum()),
        "active_windows": int(comparison.positive_signal_windows.sum()),
        **diff,
    }
    print(row, flush=True)
    pd.DataFrame([row]).to_csv(
        HERE / "compressed_pass.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
