"""Test whether a shared gain fitted on training residuals corrects volume errors.

The fitted scalar is an experimental change to the physical depth at every
divide. It can be folded into the deployment linear head before clamping. We
evaluate its effect on the flow-dependent projection without refitting timing.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from approximation import layers
from independent import selected
from panels import HERE, OUT, PANELS, panel_case
from replay import PLAN
from scipy.fft import irfft, next_fast_len, rfft


@dataclass
class Case:
    gauge: str
    study: object
    source: bool
    x: np.ndarray
    taps: np.ndarray
    weight: np.ndarray

    def project(self, alpha):
        hours = self.x.shape[1]
        n = next_fast_len(hours + self.taps.shape[2] - 1, real=True)
        result = np.zeros(n // 2 + 1, complex)
        for chunk, k in zip(layers(alpha * self.x, self.weight, "layers"), self.taps):
            result += (rfft(chunk, n) * rfft(k, n) * self.weight[:, None]).sum(0)
        return irfft(result, n)[:hours]

    def read(self, q, p):
        y = self.study.observed_depth()[0, p].numpy()
        valid = np.isfinite(y)
        return y[valid], q[p][valid]


def gains(cases, initial, offset):
    # For a fixed hydrograph response, derivative of the training objective
    # is 2*(a*alpha-b). This trial accounts for depth-dependent transport
    # when checking performance. The initial scalar calculation is linear.
    a = b = c = d = 0.0
    for case, q in zip(cases, initial):
        if not case.source:
            continue
        y, x = case.read(q, case.study.train)
        s = y.std() + offset
        a += (x @ x) / (len(y) * s**2)
        b += (x @ y) / (len(y) * s**2)
        denom = (y.mean() + 0.002) ** 2
        c += x.mean() ** 2 / denom
        d += x.mean() * y.mean() / denom
    return {"base": 1.0, "hourly": b / a, "balanced": (b + d) / (a + c)}


def gather(name):
    folder = OUT / name
    k = selected(name)
    cfg = json.loads((folder / "config.json").read_text())
    paths = json.loads(PLAN.read_text())["train"]
    cases = []
    for role, ids in enumerate(PANELS[cfg["panel"]]):
        for g in ids:
            s, taps = panel_case(paths[g], g, "short" if role else cfg["clock"])
            with np.load(folder / f"external{k}/{g}.npz") as z:
                assert z["gauge"] == g and z["split"] == s.validation.start
                np.testing.assert_array_equal(s.domain.network.divide_ids, z["divides"])
                x = z["local"].astype(float)
            areas = np.array(s.domain.network.area_km2)
            cases.append(Case(g, s, role == 0, x, taps.numpy(), areas / areas.sum()))
    return cases, cfg["recipe"]["offset"]


def evaluate(name):
    cases, offset = gather(name)
    if any(c.x.shape[1] != c.study.validation.stop for c in cases):
        raise ValueError("Incomplete weather record")
    base = [c.project(1.0) for c in cases]
    for style, alpha in gains(cases, base, offset).items():
        assert alpha > 0.0
        for c, q0 in zip(cases, base):
            q = q0 if style == "base" else c.project(alpha)
            cuts = (
                {"fit": c.study.train, "future": c.study.validation}
                if c.source
                else {"probe": c.study.validation}
            )
            for role, cut in cuts.items():
                y, sim = c.read(q, cut)
                nse = 1 - ((y - sim) ** 2).mean() / y.var()
                bias = 100 * (sim.sum() / y.sum() - 1)
                yield {
                    "trial": name,
                    "method": style,
                    "gain": alpha,
                    "period": role,
                    "gauge": c.gauge,
                    "nse": nse,
                    "bias_pct": bias,
                    "passes": int(nse >= 0.5 and abs(bias) <= 25),
                }


def main():
    torch.set_num_threads(1)
    rows = []
    for path in sorted(OUT.glob("pilot_*/external*/mc.csv")):
        name = path.parents[1].name
        rows.extend(evaluate(name))
        print("complete", name, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(HERE / "gain_check.csv", index=False, float_format="%.9g")
    print(
        data.groupby(["period", "trial", "method"])
        .agg(
            gain=("gain", "mean"),
            passes=("passes", "sum"),
            med_nse=("nse", "median"),
            abs_bias=("bias_pct", lambda x: x.abs().median()),
            bias=("bias_pct", "median"),
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
