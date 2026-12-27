"""Recompute source validation tables after the full v10 replay finishes."""

import os
import subprocess
import sys
from io import StringIO

import numpy as np
from decompose import PASSES, REPLAY
from source_data import HERE, REPO, TMP, table


def refresh():
    missing = []
    for g in table("sources.csv").gauge:
        files = [
            TMP / f"{g}.npz",
            TMP / f"{g}_references.npz",
            REPLAY / "history" / f"{g}.npz",
        ]
        for epoch in PASSES:
            files.extend(
                [
                    REPLAY / f"e{epoch}" / f"{g}.npz",
                    REPLAY / f"e{epoch}" / f"{g}_local.npz",
                ]
            )
        missing.extend(path for path in files if not path.is_file())
    if missing:
        raise FileNotFoundError(
            f"Waiting for {len(missing)} source files including {missing[0]}"
        )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    for script in (
        "decompose",
        "blocks",
        "historical_records",
        "figure",
        "regimes",
        "regime_figure",
    ):
        subprocess.run(
            [sys.executable, str(HERE / f"{script}.py")], check=True, env=env, cwd=REPO
        )


def line(out, values):
    print("| " + " | ".join(str(v) for v in values) + " |", file=out)


def heading(out, names):
    line(out, names)
    line(out, ["---"] * len(names))


def percent(x):
    return f"{x:.1f}%"


def render(out, main, strata, records, drops):
    print("# The 41 source gauges span fitting and one validation year", file=out)
    print(
        "\n[Methods, timing checks and data provenance](../../regional_inputs.md)\n",
        file=out,
    )
    print(
        "Each score summarizes the same UTC record at all 41 stations. Direct flow is the area-weighted sum of local runoff. Routed flow is simulated gauge discharge. The hourly scores use each station's valid mask. The last two columns use identical complete 168-hour blocks for hourly and weekly scores.\n",
        file=out,
    )
    heading(
        out,
        [
            "Pass",
            "Flow",
            "Period",
            "NSE median",
            "Absolute bias median",
            "Meet both",
            "Hourly on complete weeks",
            "Weekly",
        ],
    )
    for row in main.itertuples():
        line(
            out,
            [
                row.pass_count,
                row.mode,
                row.period,
                f"{row.med_nse:.3f}",
                percent(row.med_abs_bias),
                row.passed,
                f"{row.med_hourly_weekly_mask_nse:.3f}",
                f"{row.med_weekly_nse:.3f}",
            ],
        )
    print("\n## The validation residual separates into three terms\n", file=out)
    print(
        "The first three percentages give station means of the fractions of squared error due to standardized mean error, scale mismatch and imperfect correlation. The correlation term includes both timing and hydrograph shape. The last columns report the median fraction of squared error in the worst consecutive 168 hours and the number of stations where a fitted affine transformation with nonnegative slope could not reach NSE 0.5 even on these same observations.\n",
        file=out,
    )
    heading(
        out,
        [
            "Pass",
            "Flow",
            "Mean",
            "Scale",
            "Correlation",
            "Largest week",
            "Affine bound below 0.5",
        ],
    )
    for row in main.query("period=='validation'").itertuples():
        line(
            out,
            [
                row.pass_count,
                row.mode,
                percent(row.mean_bias_error_pct),
                percent(row.mean_spread_error_pct),
                percent(row.mean_correl_error_pct),
                percent(row.med_week_sse_pct),
                row.affine_bound_below_target,
            ],
        )
    print("\n## Storm seasons contribute different shares of loss\n", file=out)
    print(
        "Shares here use the unrounded v10 depth-normalized loss averaged across stations. The last columns show the fraction of this same fixed validation loss at hours when the current or previous 167 validation hours included a 1-, 3-, 7- or 30-day precipitation record relative to the named training history. Only that record definition changes.\n",
        file=out,
    )
    heading(
        out,
        [
            "Pass",
            "Flow",
            "Oct–Dec",
            "Jan–Mar",
            "Apr–Jun",
            "Jul–Sep",
            "Original wet records",
            "Decade wet records",
        ],
    )
    weather = records.query("interval=='1_3_7_30d' & type=='wet'").set_index(
        ["pass_count", "mode", "history"]
    )
    for (stage, mode), a in strata.query(
        "period=='validation' & axis=='season'"
    ).groupby(["pass_count", "mode"]):
        s = a.set_index("stratum").loss_pct
        np.testing.assert_allclose(s.sum(), 100)
        fmt = [percent(s[i]) for i in ("OND", "JFM", "AMJ", "JAS")]
        rain = [
            percent(weather.loc[(stage, mode, history), "exposure_loss_pct"])
            for history in ("original", "decade")
        ]
        line(out, [stage, mode, *fmt, *rain])
    print("\n## The ranking responds to omitted periods\n", file=out)
    print(
        "Each row counts checkpoint selections when the same dates are deleted at all gauges. Moving 7-day omissions start at midnight daily. Calendar months and water-year quarters are omitted whole. Folds overlap, so counts are sensitivity checks. The paired criterion counts simultaneous successes, then favors higher median NSE and lower median absolute bias.\n",
        file=out,
    )
    heading(
        out,
        ["Flow", "Deletion", "Rule", "Folds", "Select 72", "Select 144", "Select 162"],
    )
    for row in drops.query("omission!='all' & ranking!='nnse'").itertuples():
        assert row.min_gauges == 41
        line(
            out,
            [
                row.mode,
                row.omission,
                row.ranking,
                row.folds,
                row.select_72,
                row.select_144,
                row.select_162,
            ],
        )


def main():
    refresh()
    main = table("replay_summary.csv")
    assert len(main) == 12
    output = StringIO()
    render(
        output,
        main,
        table("strata.csv"),
        table("record_effects.csv"),
        table("omission_summary.csv"),
    )
    (HERE / "replay_tables.md").write_text(output.getvalue())


if __name__ == "__main__":
    main()
