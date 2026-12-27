"""Change only CUDA launch geometry. Compare full states, discharge and gradients."""

from time import monotonic
from unittest.mock import patch

import pandas as pd
import torch
from batch_benchmark import inputs, partitions
from diagnose import HERE
from replay import log

from neuralngen.distributed import _cuda
from neuralngen.distributed.routing import route_cuda_group


def layout(kind):
    def dimensions(cells, limit):
        if kind == "legacy":
            width = 32 if cells <= 32 else 64
        else:
            width = 128 if kind == "single128" else 256
            width = min(width, ((cells + 31) // 32) * 32)
        grid = min((cells + width - 1) // width, limit)
        if kind.startswith("single") or (kind == "mixed" and cells <= 768):
            grid = 1
        return grid, width

    return dimensions


def job(channels, inputs, mode, limit, grad=False):
    values, total, balance = [], 0, 0
    torch.cuda.synchronize()
    start = monotonic()
    from cuda.bindings import driver

    launch = driver.cuLaunchCooperativeKernel

    def alternate(*args):
        # Single-block experiments only need block-level synchronization.
        return driver.cuLaunchKernel(*args, 0) if args[1] == 1 else launch(*args)

    with patch.object(_cuda, "_layout", layout(mode)), patch.object(
        driver, "cuLaunchCooperativeKernel", alternate
    ):
        for cut in partitions(channels, limit):
            ch = channels[cut]
            lateral = [q.detach().requires_grad_(grad) for q in inputs[cut]]
            out = route_cuda_group(ch, lateral, [None] * len(ch))
            for result in out:
                values.extend(
                    [result.discharge.detach(), *(a.detach() for a in result.state)]
                )
                total += result.steps
                balance = max(balance, float(result.residual.detach().abs().max()))
            if grad:
                loss = sum(
                    (r.discharge[c.terminal] ** 2).sum() for c, r in zip(ch, out)
                )
                values.extend(torch.autograd.grad(loss, lateral))
    torch.cuda.synchronize()
    assert all(torch.isfinite(v).all() for v in values)
    return values, {
        "layout": mode,
        "limit": limit,
        "derivative": grad,
        "seconds": monotonic() - start,
        "total_steps": total,
        "balance_m3": balance,
    }


def main():
    from cuda.bindings import driver

    torch.set_num_threads(1)
    channels, series = inputs(torch.device("cuda:0"))
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    maximum = _cuda._check(
        driver.cuFuncGetAttribute(attr, channels[0]._cuda_mesh.kernel)
    )
    log("block size limit", maximum)
    assert maximum >= 256
    modes = ["legacy", "wide", "single128", "single256", "mixed"]
    rows = []
    for m in modes:
        job(channels, [x[:, :3] for x in series], m, 41)
    for j, (name, width) in enumerate(
        [("winter", 72), ("summer", 72), ("peak", 72), ("adjoint", 8)]
    ):
        rates = []
        for x in series:
            if name == "winter":
                a = 26_000
            elif name == "summer":
                a = 31_000
            else:
                a = 744 + int(x[:, 744:24648].sum(0).argmax()) - width // 2
            rates.append(x[:, a : a + width])
        reference = None
        for limit in (8,) if name == "adjoint" else (41, 8):
            for mode in modes[j:] + modes[:j]:
                data, info = job(channels, rates, mode, limit, grad=name == "adjoint")
                if reference is None:
                    reference = data, info
                vals, original = reference
                assert original["total_steps"] == info["total_steps"]
                assert len(vals) == len(data)
                change = max(float((a - b).abs().max()) for a, b in zip(vals, data))
                assert change == 0.0, (mode, name, change)
                info.update(period=name, hours=width, max_abs_change=change)
                log(name, limit, mode, round(info["seconds"], 4), "s", change)
                rows.append(info)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "layout.csv", index=False, float_format="%.10g")
    print(df[~df.derivative].groupby(["limit", "layout"]).seconds.sum().round(4))


if __name__ == "__main__":
    main()
