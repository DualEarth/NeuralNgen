"""Write score rows and check summaries from the model interface tests."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "runs/owp_progress_build"
DATA = HERE / "results"
NAMES = {
    "01547700": "Marsh Creek, PA",
    "01423000": "West Branch Delaware River, NY",
    "01557500": "Bald Eagle Creek, PA",
    "07263295": "Maumelle River, AR",
    "12167000": "North Fork Stillaguamish River, WA",
    "12041200": "Hoh River, WA",
    "14216500": "Muddy River, WA",
    "14185900": "Quartzville Creek, OR",
    "01350000": "Schoharie Creek, NY",
    "01545600": "Young Womans Creek, PA",
    "02027000": "Tye River, VA",
    "03173000": "Walker Creek, VA",
    "01638480": "Catoctin Creek, VA",
    "06919500": "Cedar Creek, MO",
    "06224000": "Bull Lake Creek, WY",
    "06221400": "Dinwoody Creek, WY",
    "02056900": "Blackwater River, VA",
    "02245500": "South Fork Black Creek, FL",
    "06289000": "Little Bighorn River, MT",
    "08196000": "Dry Frio River, TX",
}


def read(path):
    return pd.read_csv(path, dtype={"gauge": str})


def gauge_rows():
    scores = (
        read(DATA / "gauge_scores.csv")
        .query("period == 'test'")
        .set_index("gauge", verify_integrity=True)
    )
    sites = read(DATA / "stations.csv").set_index("gauge")
    assert set(scores.index) == set(NAMES)
    with (WORK / "gauge_rows.tex").open("w") as stream:
        for gauge, score in scores.sort_values("nse", ascending=False).iterrows():
            stream.write(
                rf"{gauge} & {NAMES[gauge]} & {sites.at[gauge, 'divides']} & "
                rf"\({score.nse:.3f}\) & \({score.volume_bias_pct:+.1f}\) & "
                rf"{score.rmse_m3s:.2f} & {'Yes' if score.passed else 'No'}\\" + "\n"
            )


def transfer_results():
    checks = HERE.parent / "runs/owp_progress_checks"
    direct = read(checks / "all.csv")
    native = read(checks / "native.csv")
    assert direct.divide_id.nunique() == len(direct) == 6233
    assert direct.gauge.nunique() == 90 and direct.hours.eq(336).all()
    owp = native.query("bmi=='owp_a'").copy()
    assert owp.divide_hours.sum() == 5712 and owp.divides.sum() == 17
    groups = direct.groupby("gauge", as_index=False).agg(
        divides=("divide_id", "size"),
        divide_hours=("hours", "sum"),
        max_abs_depth_mm=("max_abs_depth_mm", "max"),
        max_abs_flow_m3s=("max_abs_flow_m3s", "max"),
    )
    groups["bmi"] = "OWP"
    owp["bmi"] = "OWP in NextGen"
    result = pd.concat([groups, owp], ignore_index=True)
    result.to_csv(DATA / "interface_checks.csv", index=False)
    print(
        result.groupby("bmi").agg(
            {
                "divide_hours": "sum",
                "max_abs_depth_mm": "max",
                "max_abs_flow_m3s": "max",
            }
        )
    )


if __name__ == "__main__":
    gauge_rows()
    transfer_results()
