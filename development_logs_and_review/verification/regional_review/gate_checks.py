"""Numerical controls for the CPU gate audit."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import pandas as pd
import torch
from gate_audit import HERE, Gauge, access, setup
from gate_fit import fit_pass
from owp_regional import Panel
from panel_match import collect

from neuralngen.distributed.travel import TravelProjection


def local_check():
    weights = torch.tensor([[0.2, 0.8]], dtype=torch.double)
    taps = torch.zeros((3, 2, 4), dtype=torch.double)
    for d in range(2):
        for layer in range(3):
            taps[layer, d, 3 - d - layer] = 1.0
    r = TravelProjection(weights, taps, 3)
    base = torch.full((2, 6), -0.1, dtype=torch.double)
    expected = [
        (base.clone(), [0, 0, 0], [0, 0, 0], [False, False, False]),
        (base.clone(), [0, 0, 0.8], [0, 0, 0.8], [True, True, True]),
        (base.clone(), [0, 0.8, 0], [0, 0, 0], [True, True, True]),
        (base.clone(), [0.8, 0.2, 0.8], [0.8, 0.2, 0.8], [True, True, True]),
    ]
    expected[1][0][1, 3] = 0.01
    expected[2][0][1, 2] = 0.01
    expected[3][0][1, 3] = 1
    expected[3][0][0, 3] = 1
    expected[3][0][1, 4] = 0.1
    for z, total, current, opened in expected:
        full, now, any_open = access(r, z, 3)
        jac = torch.autograd.functional.jacobian(lambda u: r(u.clamp_min(0), 3)[0], z)
        torch.testing.assert_close(full, jac.sum((1, 2)), atol=1e-12, rtol=0)
        torch.testing.assert_close(now, jac[:, :, -3:].sum((1, 2)), atol=1e-12, rtol=0)
        torch.testing.assert_close(
            full, torch.tensor(total, dtype=torch.double), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            now, torch.tensor(current, dtype=torch.double), atol=1e-12, rtol=0
        )
        assert any_open.tolist() == opened
    print("Four analytic activation and travel cases agree with the full Jacobian.")


def recorded(model, panel, gauges, file, prior=None):
    def run(opt):
        if prior is not None:
            opt.load_state_dict(prior["optimizer"])
        fit_pass(model, panel, opt, gauges, 1, monotonic(), file, prior)

    return collect(model, run)


def compare(name, expected, actual, start):
    assert len(expected) == len(actual)
    for i, (a, b) in enumerate(zip(expected, actual), start):
        row = {"comparison": name, "week": i}
        for label, u, v in zip(
            ["gradient", "parameter", "adam_m", "adam_v", "cpu_rng"], a, b
        ):
            row[label + "_max_diff"] = float((u.double() - v.double()).abs().max())
            assert torch.equal(u, v), (name, i, label)
        yield row


def main():
    torch.set_num_threads(1)
    local_check()
    pairs, m = setup()
    studies = tuple(s for s, _ in pairs)
    region = SimpleNamespace(
        studies=studies, first=studies[0], device=torch.device("cpu")
    )
    panel = Panel(region, torch.cat([t for _, t in pairs], dim=1))
    start = {k: v.clone() for k, v in m.state_dict().items()}
    random = torch.get_rng_state()
    expected = collect(m, lambda opt: panel.fit_pass(m, opt, 1))
    m.load_state_dict(start)
    torch.set_rng_state(random)
    with TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "first.pt"
        gauges = [Gauge(s, t) for s, t in pairs]
        current = recorded(m, panel, gauges, path)
        prior = torch.load(path, map_location="cpu", weights_only=True)
        assert len(prior["items"]) == 1
        m.load_state_dict(prior["model"])
        fresh = [Gauge(s, t) for s, t in pairs]
        replay = recorded(m, panel, fresh, path, prior)
    result = [
        *compare("full", expected, current, 1),
        *compare("restored", expected[1:], replay[:-1], 2),
    ]
    pd.DataFrame(result).to_csv(HERE / "prefix.csv", index=False)
    print(
        "All first-eight update controls agree exactly, including the recovered state."
    )


if __name__ == "__main__":
    main()
