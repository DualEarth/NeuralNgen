"""Attribute apparent zero flow to a lack of lateral input or prior storage."""

import numpy as np
import pandas as pd
import torch
from gate_audit import HERE, RUN, TINY, Gauge, setup


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    pairs, m = setup()
    m.load_state_dict(
        torch.load(RUN / "pass14.pt", map_location="cpu", weights_only=True)
    )
    baseline = pd.read_csv(HERE / "frozen_14_weekly.csv.gz", dtype={"gauge": str})
    rows = []
    comparisons = []
    for s, taps in pairs:
        g = Gauge(s, taps)
        with np.load(RUN / "external14" / f"{g.id}.npz") as d:
            assert str(d["digest"]) == m.digest().hex()
            assert str(d["gauge"]) == g.id and int(d["split"]) == s.train.stop
            assert pd.Timestamp(str(d["start"])) == s.domain.times[0]
            np.testing.assert_array_equal(g.divides, d["divides"])
            x = torch.from_numpy(d["local"][:, : s.train.stop])
            scale = 3.6 / s.gauges[0].area_km2
            direct = d["direct"][: s.train.stop] * scale
            independent = d["q"][: s.train.stop] * scale
        np.testing.assert_allclose(
            direct, (g.weights @ x.double()).numpy()[0], atol=1e-10, rtol=1e-9
        )
        observed = g.y.numpy()
        pred = np.full(len(observed), np.nan)
        checks = baseline[(baseline.gauge == g.id) & (baseline.draw == 0)].set_index(
            "week"
        )
        for w, cut in enumerate(g.windows, 1):
            z = x[:, cut.start - g.r.prefix : cut.stop]
            pred[cut] = g.r(z, cut.stop - cut.start)[0].numpy()
            v = np.isfinite(observed[cut])
            if v.any():
                y = observed[cut][v]
                q = pred[cut][v]
                comparisons.append(
                    {
                        "gauge": g.id,
                        "week": w,
                        "loss_abs_diff": abs(
                            ((q - y) ** 2).sum() - checks.loc[w, "q_sse"]
                        ),
                        "flow_abs_diff": abs(q.sum() - checks.loc[w, "q_total"]),
                    }
                )
        wet = (observed > 0) & np.isfinite(pred)
        assert wet.sum() == checks.wet_hours.sum()
        for threshold in (TINY, 1e-5, 1e-3):
            laterals = direct > threshold
            age = np.arange(len(laterals)) - np.maximum.accumulate(
                np.where(laterals, np.arange(len(laterals)), -len(laterals))
            )
            dry_p = wet & (pred <= threshold)
            dry_m = wet & (independent <= threshold)
            dry_d = wet & ~laterals
            masks = {
                "direct": dry_d,
                "projection": dry_p,
                "mc": dry_m,
                "current": dry_p & (age == 0),
                "past_day": dry_p & (age > 0) & (age <= 24),
                "older": dry_p & (age > 24) & (age < 336),
                "none": dry_p & (age >= 336),
                "also_mc": dry_p & dry_m,
                "only_mc": dry_m & ~dry_p,
                "stored_projection": dry_d & ~dry_p,
                "stored_mc": dry_d & ~dry_m,
            }
            assert (
                sum(masks[k].sum() for k in ("current", "past_day", "older", "none"))
                == dry_p.sum()
            )
            out = {
                "gauge": g.id,
                "threshold": threshold,
                "wet_hours": wet.sum(),
                "wet_mm": observed[wet].sum(),
            }
            for k, mask in masks.items():
                out[k + "_hours"] = mask.sum()
                out[k + "_mm"] = observed[mask].sum()
            rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "flow_paths.csv", index=False, float_format="%.12g")
    table = df.drop(columns=["gauge"]).groupby("threshold").sum()
    table.to_csv(HERE / "flow_totals.csv", float_format="%.12g")
    print(table.T.round(4).to_string())
    check = pd.DataFrame(comparisons)
    print("Max absolute weeks", check[["loss_abs_diff", "flow_abs_diff"]].max())
    count = (baseline[baseline.draw == 0].wet_zero_flow).sum()
    print(
        "Dry observations in weighted audit and replay",
        count,
        table.loc[TINY, "projection_hours"],
    )


if __name__ == "__main__":
    main()
