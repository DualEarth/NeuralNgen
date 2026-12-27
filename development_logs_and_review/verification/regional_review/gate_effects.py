"""Account for derivative magnitudes in archived first-order conflicts."""

import numpy as np
import pandas as pd
from gate_summary import HERE, emit


def budget(gains):
    a = np.asarray(gains)
    pos = a.clip(min=0).sum()
    neg = (-a).clip(min=0).sum()
    return {
        "improving": int((a > 0).sum()),
        "adverse": int((a < 0).sum()),
        "help": pos,
        "harm": neg,
        "net": pos - neg,
        "harm_over_help_pct": 100 * neg / pos if pos > 0 else np.nan,
    }


def main():
    gauges, weeks, alignment = [
        pd.read_csv(HERE / f"vector_{key}.csv.gz", dtype={"gauge": str})
        for key in ("gauge", "week", "alignment")
    ]
    keys = ["week", "draw"]
    d = gauges.merge(
        weeks[keys + ["aggregate", "clip_value"]], on=keys, validate="many_to_one"
    )
    f = pd.read_csv(HERE / "frozen_14_weekly.csv.gz", dtype={"gauge": str})
    d = d.merge(
        f[keys + ["gauge", "depth", "loss"]], on=[*keys, "gauge"], validate="one_to_one"
    )
    assert len(d) == 3790 * 3
    # Positive gain is a decrease in that gauge's contribution to loss.
    d["gain"] = d["norm"] * d["aggregate"] * d["cosine"]
    np.testing.assert_allclose(
        d.groupby(keys).gain.sum().sort_index(),
        weeks.set_index(keys)["aggregate"].sort_index() ** 2,
        atol=1e-10,
        rtol=1e-8,
    )
    overview = []
    individual = []
    compare = []
    for draw, g in d.groupby("draw"):
        conflict = g.opposed == 1
        shares = {
            "draw": draw,
            "opposed_pct_depth": 100 * g.loc[conflict, "depth"].sum() / g.depth.sum(),
            "opposed_pct_loss": 100 * g.loc[conflict, "loss"].sum() / g.loss.sum(),
        }
        for clipped in (False, True):
            tag = {**shares, "clipped": int(clipped)}
            e = g.gain * (g.clip_value if clipped else 1.0)
            batch = budget(e)
            overview.append({**tag, **batch})
            sub = g.assign(value=e)
            for gauge, p in sub.groupby("gauge"):
                individual.append(
                    {
                        "draw": draw,
                        "clipped": int(clipped),
                        "gauge": gauge,
                        **budget(p.value),
                    }
                )
    w = [weeks[weeks.draw == i].set_index("week").sort_index() for i in range(3)]
    for draw in (1, 2):
        a = (
            alignment[(alignment.left == 0) & (alignment.right == draw)]
            .set_index("week")
            .sort_index()
        )
        assert len(a) == 522
        support = w[0]["aggregate"] * w[draw]["aggregate"]
        dot = a.aggregate_cos * support
        for clipped in (False, True):
            e = dot * (w[draw].clip_value if clipped else 1.0)
            self_gain = w[0]["aggregate"] ** 2 * (w[0].clip_value if clipped else 1.0)
            compare.append(
                {
                    "draw": draw,
                    "clipped": int(clipped),
                    "net_relative_to_deterministic_pct": 100
                    * e.sum()
                    / self_gain.sum(),
                    **budget(e),
                }
            )
    for key, arr in (
        ("effects", overview),
        ("effects_gauges", individual),
        ("effects_cross", compare),
    ):
        out = pd.DataFrame(arr)
        emit(key, out)
        print(
            out[out.net <= 0].to_string(index=False)
            if key == "effects_gauges"
            else out.round(6).to_string(index=False)
        )


if __name__ == "__main__":
    main()
