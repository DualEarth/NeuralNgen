"""Test an alternative spatial runoff field through the nonlinear CPU solver.

For each v10 source case use the 192 hours before its largest generated inflow
and the following 120 hours, including the peak. The comparison preserves the
total input at every hour and replaces every local rate with its area mean.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from events import OUT, ROOT, sources, storm

from neuralngen.distributed.routing import TRAINING_CFL_FACTOR, SaintVenant

HERE = Path(__file__).resolve().parent
RAW = ROOT / "runs/regional_v11/redistribution"


@torch.no_grad()
def event(job):
    g, net = job
    start = monotonic()
    x, index, times = storm(g, net)
    a = torch.tensor(net.area_km2, dtype=torch.double)
    mean = x.sum(0, keepdim=True) / a.sum()
    flat = a[:, None] * mean
    torch.testing.assert_close(x.sum(0), flat.sum(0), rtol=1e-12, atol=1e-12)
    # Match the controller study. Both clocks ingest the exact same fields
    # for a given run, including any nonzero storage after the 192 h warm-up.
    with np.load(OUT / f"controller_{g}.npz") as data:
        assert str(data["gauge"]) == g
        assert str(data["utc"]) == str(times[192])[:19]
        baseline = data["q995"]
    ch = SaintVenant(net, proposal_factor=TRAINING_CFL_FACTOR)
    warm = SaintVenant(net)(flat[:, :192])
    pred = ch(flat[:, 192:], warm.state)
    q = pred.discharge[ch.terminal].sum(0).numpy()
    assert np.isfinite(q).all() and len(q) == len(baseline) == 120
    with np.load(ROOT / f"runs/regional_v11/e3/{g}_local.npz") as local:
        y = local["observed"][index : index + 120]
    raw = x[:, 192:]
    alt = flat[:, 192:]
    ok = np.isfinite(y)
    d = q - baseline
    varsum = np.sum((y[ok] - y[ok].mean()) ** 2) if ok.any() else 0.0
    sse = np.sum((baseline[ok] - y[ok]) ** 2)
    other = np.sum((q[ok] - y[ok]) ** 2)
    gain = (sse - other) / varsum if varsum > 0.0 else np.nan
    moved = torch.sum((raw - alt).abs()) * 0.5 / raw.sum()
    nu = torch.linalg.vector_norm
    stats = {
        "gauge": g,
        "divides": len(net),
        "input_peak_utc": str(times[192])[:19],
        "valid": ok.sum(),
        "local_volume_moved_pct": float(moved) * 100,
        "local_l1_pct": float((raw - alt).abs().sum() / raw.sum()) * 100,
        "local_l2_pct": float(nu(raw - alt) / nu(raw)) * 100,
        "outlet_l1_pct": np.abs(d).sum() / baseline.sum() * 100,
        "outlet_l2_pct": np.linalg.norm(d) / np.linalg.norm(baseline) * 100,
        "outlet_peak_pct": (q.max() / baseline.max() - 1) * 100,
        "outlet_peak_shift_h": q.argmax() - baseline.argmax(),
        "observed_nse_change": gain,
        "observed_sse_change_pct": 100 * (other / sse - 1) if sse > 0 else np.nan,
        "change_over_gauge_error": np.linalg.norm(d[ok]) / np.sqrt(sse)
        if sse > 0
        else np.nan,
        "max_abs_balance_m3": max(float(r.residual.abs().max()) for r in (warm, pred)),
    }
    np.savez(RAW / f"{g}.npz", q=q, baseline=baseline, obs=y)
    print(
        g,
        round(monotonic() - start, 2),
        round(100 * float(moved), 3),
        round(stats["outlet_l1_pct"], 3),
        flush=True,
    )
    return stats


def main():
    torch.set_num_threads(1)
    RAW.mkdir(exist_ok=True, parents=True)
    cases = sorted(sources().items(), key=lambda x: -len(x[1]))
    with ProcessPoolExecutor(max_workers=2) as pool:
        df = pd.DataFrame(list(pool.map(event, cases)))
    df.sort_values("gauge").to_csv(
        HERE / "redistribution.csv", index=False, float_format="%.9g"
    )
    print(df.describe().round(4).T.to_string())
    print("Complete observation records")
    print(df[df.valid == 120].describe().round(4).T.to_string())


if __name__ == "__main__":
    main()
