"""A filterable companion to the report, built from the reviewed CSV outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.page import PageMargins

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "verification/regional_replay"
T = V.parent / "regional_trials"
I = V.parent / "regional_inputs"
X = V.parent / "regional_transfer"
PATH = ROOT / "regional_scorebook.xlsx"
INK, TEAL, RUST = "163148", "007569", "963F1B"
TEXT, FAINT, WHITE = "203C51", "EFF5F7", "FFFFFF"
PASS, FAIL = "D8F1E4", "FCEBE4"
FORMATS = {
    "num": "#,##0",
    "nse": "0.000;[Red](0.000);0.000",
    "dec": "0.000;-0.000;0.000",
    "pct": '0.0"%" ;-0.0"%";0.0"%"',
    "water": "0.00;-0.00;0.00",
    "lag": "+0;-0;0",
    "sci": "0.00E+00",
    "ratio": "0.0%",
}


def data(directory, name):
    return pd.read_csv(directory / (name + ".csv"), dtype={"gauge": str, "huc_02": str})


def fill(color):
    return PatternFill("solid", fgColor=color)


def write(
    ws, r, c, x, *, bg=WHITE, color=TEXT, bold=False, size=10, align="left", fmt=None
):
    if isinstance(x, np.generic):
        x = x.item()
    if pd.isna(x):
        x = None
    cell = ws.cell(r, c, x)
    cell.fill = fill(bg)
    cell.font = Font(name="Calibri", size=size, color=color, bold=bold)
    cell.alignment = Alignment(
        horizontal=align, vertical="center", indent=0 if align == "center" else 1
    )
    if fmt:
        cell.number_format = FORMATS[fmt]
    return cell


def strip(ws, r, count, text, **opts):
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=count)
    return write(ws, r, 1, text, **opts)


def base(ws, widths, heading, sub):
    n = len(widths)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_margins = PageMargins(
        left=0.35, right=0.35, top=0.4, bottom=0.55, header=0.15, footer=0.2
    )
    ws.oddFooter.left.text = (
        "NeuralNgen   /   Regional runoff experiments   /   27 December 2026"
    )
    ws.oddFooter.right.text = "&A      &P"
    ws.sheet_properties.tabColor = TEAL
    strip(ws, 1, n, heading, bg=INK, color=WHITE, bold=True, size=16)
    strip(ws, 2, n, sub, bg=FAINT, color=INK, size=11)
    ws.row_dimensions[1].height = 37
    ws.row_dimensions[2].height = 27
    ws.row_dimensions[3].height = 7


def header(ws, r, names):
    for i, name in enumerate(names, 1):
        write(ws, r, i, name, bg=TEAL, color=WHITE, bold=True)
    ws.row_dimensions[r].height = 26


def location(cell, name):
    cell.hyperlink = Hyperlink(
        ref=cell.coordinate, location=f"'{name}'!A1", display=str(cell.value)
    )


def table(wb, title, sub, rows, columns):
    page = wb.create_sheet(title)
    n = len(columns)
    names, widths, fields, kinds = zip(*columns)
    base(page, widths, title, sub)
    header(page, 4, names)
    for r, row in enumerate(rows[list(fields)].itertuples(index=False, name=None), 5):
        page.row_dimensions[r].height = 19
        for c, (v, fmt) in enumerate(zip(row, kinds), 1):
            bg = WHITE if r % 2 else FAINT
            fg = INK if c == 1 else TEXT
            if fmt == "flag" and not pd.isna(v):
                assert v in (0, 1)
                bg, fg, v = (PASS, TEAL, "Yes") if v else (FAIL, RUST, "No")
            write(
                page,
                r,
                c,
                v,
                bg=bg,
                color=fg,
                bold=c == 1 or fmt == "flag",
                align="center" if fmt == "flag" else "left" if fmt == "id" else "right",
                fmt=fmt if fmt in FORMATS else None,
            )
    page.auto_filter.ref = f"A4:{get_column_letter(n)}{len(rows) + 4}"
    page.freeze_panes = "B5"
    page.print_title_rows = "1:4"


def guide(wb, apps):
    front = wb.active
    front.title = "Read me"
    n = 8
    base(
        front,
        [18, 17, 18, 16, 16, 18, 17, 19],
        "NeuralNgen    /    Source basin evidence",
        "41 source gauges   •   2,348 divides   •   Hourly records in UTC   •   WY2012 runs from October 2011 through September 2012",
    )
    front.sheet_properties.tabColor = INK
    header(
        front,
        4,
        [
            "v10 pass",
            "Fit NSE",
            "WY2012 NSE",
            "Abs. bias",
            "Qualify",
            "Gauge count",
            "Lag (h)",
            "Decision",
        ],
    )
    summary = data(V, "summary")
    d = summary[summary["mode"] == "routed"]
    for r, num in enumerate([72, 144, 162], 5):
        pair = d[d.pass_count == num].set_index("period")
        s = pair.loc["validation"]
        front.row_dimensions[r].height = 22
        for c, (v, k) in enumerate(
            zip(
                [
                    num,
                    pair.loc["fit"].median_nse,
                    s.median_nse,
                    s.med_abs_bias_pct,
                    s.passed,
                    s.gauges,
                    s.med_lag_h,
                    {72: "Archived", 144: "", 162: "Joint target"}[num],
                ],
                ["num", "nse", "nse", "pct", "num", "num", "lag", None],
            ),
            1,
        ):
            write(
                front,
                r,
                c,
                v,
                align="center",
                fmt=k,
                bg=PASS if num == 162 else FAINT if r % 2 else WHITE,
                bold=num == 162,
            )
    strip(
        front,
        9,
        n,
        "Qualifying gauges meet both hourly NSE ≥ 0.50 and absolute volume bias ≤ 25%. Statistics above are routed medians or counts.",
        bold=True,
    )
    strip(
        front,
        10,
        n,
        "The archived export is unchanged. The joint rule ranks by count, median NSE, then median absolute bias. The 26 formal holdouts are excluded.",
    )
    strip(
        front,
        11,
        n,
        "Negative NSE appears in red parentheses. Positive bias means excess water. Positive lag means late arrival. Blank numeric entries are undefined.",
    )
    strip(
        front,
        13,
        n,
        "Open a sheet name below. Use the header filters to isolate one station, time period or model.",
        bg=INK,
        color=WHITE,
        bold=True,
        size=11,
    )
    for r, (name, desc) in enumerate(apps, 14):
        bg = FAINT if r % 2 == 0 else WHITE
        front.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
        location(write(front, r, 1, name, bold=True, color=TEAL, bg=bg), name)
        front.merge_cells(start_row=r, start_column=3, end_row=r, end_column=n)
        write(front, r, 3, desc, bg=bg)
    for r in range(9, 14 + len(apps)):
        front.row_dimensions[r].height = 24
    front.page_setup.fitToHeight = 1


def main():
    wb = Workbook()
    apps = []

    def add(name, desc, note, d, columns):
        table(wb, name, note, d, columns)
        apps.append((name, desc))

    gauge = ("Gauge", 15, "gauge", "id")
    num = ("Pass", 12, "pass_count", "num")
    period = ("Period", 17, "period", "id")
    nse = ("Hourly NSE", 17, "nse", "nse")
    bias = ("Bias", 15, "bias_pct", "pct")
    passed = ("Qualifies", 15, "passed", "flag")
    selected = data(I, "selection_by_station").sort_values("gauge")
    assert len(selected) == 41 and selected.gauge.is_unique
    selected["gauge_name"] = selected.gauge_name.str.title()
    add(
        "Checkpoint choice",
        "Compare each source station across all three routed checkpoints.",
        "WY2012    /    Bias columns show absolute volume bias. A station must clear both thresholds in the same year.",
        selected,
        [
            gauge,
            ("Station", 55, "gauge_name", "id"),
            ("HUC2", 12, "huc_02", "id"),
            ("Hours", 13, "valid", "num"),
        ]
        + [
            item
            for k in [72, 144, 162]
            for item in [
                (f"NSE {k}", 15, f"nse_{k}", "nse"),
                (f"Bias {k}", 15, f"absolute_bias_pct_{k}", "pct"),
                (f"Meets {k}", 15, f"win_{k}", "flag"),
            ]
        ],
    )
    scores = data(V, "scores")
    assert len(scores) == 492 and set(scores.gauge) == set(selected.gauge)
    assert (
        scores.passed.tolist()
        == ((scores.nse >= 0.5) & (scores.bias_pct.abs() <= 25)).tolist()
    )
    add(
        "Before and after",
        "All 492 comparisons on identical observed hours, with lag and peak flow.",
        "Direct is upstream generation. Routed is gauge discharge. Flow is in m³/s. Lag maximizes hourly correlation over ±24 hours.",
        scores.sort_values(["gauge", "period", "pass_count", "mode"]),
        [
            gauge,
            num,
            period,
            ("Water", 15, "mode", "id"),
            ("Hours", 14, "valid", "num"),
            nse,
            bias,
            passed,
            ("Lag (h)", 14, "lag_h", "lag"),
            ("Correlation", 18, "r", "dec"),
            ("SD ratio", 15, "sd_ratio", "dec"),
            ("Model peak", 18, "max_q", "water"),
            ("Observed peak", 20, "max_obs", "water"),
        ],
    )
    s = data(V, "changes")
    add(
        "Travel",
        "Differences in NSE and timing when the same generated water is routed.",
        "Changes are routed minus direct. The hydraulic lag compares outlet and generated flow. Bias changes are percentage points.",
        s.sort_values(["gauge", "pass_count", "period"]),
        [
            gauge,
            num,
            period,
            ("Lag (h)", 17, "hydraulic_lag_h", "lag"),
            ("Aligned correlation", 25, "hydraulic_r_at_lag", "dec"),
            ("NSE change", 19, "nse_change", "dec"),
            ("Abs. bias change", 24, "abs_bias_change_pct", "dec"),
        ],
    )
    z = data(I, "regimes")
    add(
        "Year shift",
        "Identify changes in discharge, variability and precipitation at pass 162.",
        "Ratios are WY2012 divided by fitting. Q/P is the fraction of precipitation observed as runoff. RMSE uses the same gauge in both periods.",
        z[z.pass_count == 162].sort_values("gauge"),
        [
            gauge,
            ("Fit Q/P", 14, "q_over_p", "ratio"),
            ("WY2012 Q/P", 18, "validation_q_over_p", "ratio"),
            ("Model Q/P", 17, "modeled_q_over_p", "ratio"),
            ("Precipitation", 19, "precip_ratio", "dec"),
            ("Discharge", 17, "flow_ratio", "dec"),
            ("Flow SD", 15, "sd_ratio", "dec"),
            ("RMSE", 14, "rmse_ratio", "dec"),
            ("Fit NSE", 16, "fit_nse", "nse"),
            ("WY2012 NSE", 19, "validation_nse", "nse"),
            ("Bias", 16, "validation_bias", "pct"),
        ],
    )
    m = data(X, "comparisons")
    add(
        "Alternate channel",
        "Five-minute Muskingum–Cunge and full nonlinear routing at the same local forcing.",
        "WY2012    /    Scores use five-minute routing. Changes compare to Saint-Venant. Integrated difference sums absolute flow changes over total reference volume.",
        m[(m.period == "validation") & (m["mode"] == "mc5")].sort_values(
            ["gauge", "pass_count"]
        ),
        [
            gauge,
            num,
            nse,
            bias,
            passed,
            ("NSE change", 19, "nse_difference", "dec"),
            ("Integrated difference", 28, "difference_integrated_pct", "pct"),
            ("Lag change (h)", 21, "lag_vs_reference_h", "lag"),
        ],
    )
    h = data(V, "hydraulics")
    add(
        "Hydraulics",
        "Network size, adaptive time steps and maximum hourly closure error over the full replay.",
        "Each station and checkpoint covers 33,600 hours. Time steps are seconds. Balance is the maximum absolute hourly network error in m³.",
        h.sort_values(["gauge", "pass_count"]),
        [
            gauge,
            num,
            ("Cells", 15, "cells", "num"),
            ("Substeps", 18, "steps", "num"),
            ("Mean step (s)", 22, "mean_step_s", "water"),
            ("Max. balance (m³)", 26, "max_balance_m3", "sci"),
        ],
    )
    z = data(T, "stability_gauges")
    add(
        "Local stability",
        "Agreement of independently fitted models at the original eight outlets and four probes.",
        "WY2012    /    Medians over three seed pairs. Differences use mean model volume as denominator. Spatial cosine compares deviations about the basin mean.",
        z,
        [
            gauge,
            period,
            ("History", 16, "clock", "id"),
            ("Divides", 14, "divides", "num"),
            ("Local difference", 22, "local_difference_pct", "pct"),
            ("Basin difference", 22, "area_mean_difference_pct", "pct"),
            ("Outlet difference", 23, "outlet_difference_pct", "pct"),
            ("Spatial cosine", 21, "spatial_cosine", "dec"),
            ("Annual cosine", 21, "annual_spatial_cosine", "dec"),
        ],
    )
    panel = ("Panel", 15, "panel", "id")
    seed = ("Seed", 12, "seed", "num")
    role = ("Role", 14, "role", "id")
    e = data(Path(__file__).parent, "endpoints")
    assert e.gauge.nunique() == len(e) == 33
    add(
        "Matched histories",
        "The two disjoint source panels at seed 101. Paired WY2012 scores at the fixed final update.",
        "Future covers the fitting outlets. Probes are additional sources. A decade fit uses 7,308 updates and the short fit uses 7,344. Both route continuously.",
        e.sort_values(["period", "panel", "gauge"]),
        [
            gauge,
            panel,
            period,
            ("NSE short", 16, "nse_short", "nse"),
            ("NSE decade", 17, "nse_decade", "nse"),
            ("Change", 14, "nse_change", "dec"),
            ("Bias short", 16, "bias_pct_short", "pct"),
            ("Bias decade", 17, "bias_pct_decade", "pct"),
            ("Short pass", 16, "passed_short", "flag"),
            ("Decade pass", 17, "passed_decade", "flag"),
        ],
    )
    earlier = data(T, "hindcast_sv")
    assert len(earlier) == 288
    add(
        "Four water years",
        "Forecasts from October 2008 with frozen weights. The same gauges appear at three seeds.",
        "WY2009 to WY2012    /    Short or extended history. Each model stops fitting in September 2008. Hours count only observations. All predictions use nonlinear routing.",
        earlier.sort_values(["gauge", "year", "seed", "history"]),
        [
            gauge,
            role,
            ("Year", 12, "year", "id"),
            seed,
            ("History", 18, "history", "id"),
            ("Hours", 13, "hours", "num"),
            nse,
            bias,
            passed,
            ("Lag (h)", 14, "lag_h", "lag"),
        ],
    )
    placements = pd.concat(data(T, f"placement_{k}") for k in ("pilot", "confirm"))
    add(
        "Tributary placement",
        "The same total hourly water is placed uniformly or reflected between short and long travel paths.",
        "Local and outlet columns are absolute differences divided by the corresponding original volume. The two NSE columns compare the original and control flows with observations.",
        placements.sort_values(["gauge", "period", "seed", "mode"]),
        [
            gauge,
            panel,
            period,
            seed,
            ("Control", 15, "mode", "id"),
            ("Local", 15, "local_diff_pct", "pct"),
            ("Outlet", 15, "outlet_diff_pct", "pct"),
            nse,
            ("Control NSE", 17, "nse_control", "nse"),
            passed,
            ("Control pass", 18, "passed_control", "flag"),
        ],
    )
    pulse = pd.concat(data(T, f"pulse_{k}") for k in ("original", "pilot", "confirm"))
    pulse["model"] = pulse.model.astype(str)
    add(
        "Added precipitation",
        "An extra 12 mm over six hours. Each date branches from the independent reference trajectory.",
        "Extra runoff in mm before routing. Negative and excess are percentages of area below −0.6 or above 12.6 mm at 90 days. Each pulse begins at midnight UTC.",
        pulse.sort_values(["gauge", "date", "model"]),
        [
            gauge,
            panel,
            ("Model", 15, "model", "id"),
            role,
            ("Start", 17, "date", "id"),
            ("1 day", 13, "mm_24h", "water"),
            ("7 days", 13, "mm_168h", "water"),
            ("30 days", 14, "mm_720h", "water"),
            ("90 days", 14, "mm_2160h", "water"),
            ("Negative", 15, "negative_area_pct", "pct"),
            ("Excess", 14, "excess_area_pct", "pct"),
        ],
    )
    wf = data(T, "workflow")
    assert len(wf) == 52 and wf.selected.sum() == 20
    fields = [
        "direct_nse",
        "direct_volume_bias_pct",
        "direct_correlation_lag_h",
        "routed_correlation_lag_h",
    ]
    paired = data(T, "workflow_timing")
    keys = ["gauge", "period", "pass_count"]
    wf = wf.drop(columns=fields, errors="ignore").merge(
        paired[keys + fields], how="left", on=keys, validate="one_to_one"
    )
    assert wf.direct_nse.notna().sum() == 48
    add(
        "Complete pilot",
        "Production implementation on eight gauges. Four probes were evaluated after selecting the model.",
        "Lag in hours. Selected marks the joint winner. Pass uses routed metrics. Probes have only the final routed scores and a common December 2008 start.",
        wf.sort_values(["gauge", "period", "pass_count"]),
        [
            gauge,
            period,
            num,
            ("Selected", 17, "selected", "flag"),
            ("Direct NSE", 17, "direct_nse", "nse"),
            ("Routed NSE", 17, "nse", "nse"),
            ("Direct lag", 16, "direct_correlation_lag_h", "lag"),
            ("Routed lag", 16, "routed_correlation_lag_h", "lag"),
            ("Direct bias", 17, "direct_volume_bias_pct", "pct"),
            ("Routed bias", 17, "volume_bias_pct", "pct"),
            passed,
        ],
    )
    signals = data(T, "workflow_signal")
    assert len(signals) == 112
    add(
        "Training signal",
        "Area-weighted training signal available at the eight fitting outlets during each pass.",
        "Active refers to a positive rate with a loss derivative. Water is the observed depth in weeks with access. The least covered divide is shown individually.",
        signals.sort_values(["gauge", "pass_count"]),
        [
            gauge,
            num,
            ("Divides", 13, "divides", "num"),
            ("Weeks", 14, "observed_weeks", "num"),
            ("Area (km²)", 17, "area_km2", "water"),
            ("Sensitive", 17, "rate_coverage_pct", "pct"),
            ("Active", 16, "active_coverage_pct", "pct"),
            ("Water", 15, "water_coverage_pct", "pct"),
            ("Lowest divide", 19, "min_divide_water_pct", "pct"),
            ("No signal area", 20, "area_without_positive_signal_pct", "pct"),
        ],
    )
    memory = data(T, "probe_memory")
    assert len(memory) == 104
    add(
        "Probe warm-up",
        "Effects of starting the LSTM and channel in October 2000 or December 2008 at 13 probes.",
        "Absolute differences use the whole interval. Percentages divide by the average of the two totals. Only WY2012 uses observations.",
        memory.sort_values(["gauge", "first"]),
        [
            gauge,
            panel,
            ("First UTC", 25, "first", "id"),
            ("Hours", 12, "hours", "num"),
            ("Local mm", 15, "local_l1_mm", "sci"),
            ("Outlet mm", 15, "outlet_l1_mm", "sci"),
            ("Outlet", 15, "outlet_l1_pct", "pct"),
            ("Short NSE", 18, "nse_short", "nse"),
            ("Early NSE", 18, "nse_long", "nse"),
            ("Short pass", 16, "passed_short", "flag"),
            ("Early pass", 16, "passed_long", "flag"),
        ],
    )
    comparison = data(T, "lumped_pairs")
    assert len(comparison) == 186
    add(
        "Lumped comparison",
        "Fixed endpoint of each fit with matched predictor types, data periods and optimizer budgets.",
        "The distributed result includes continuous nonlinear channel transport. The lumped baseline uses one area-mean terrain vector and predicts the outlet directly.",
        comparison.sort_values(["gauge", "period", "clock", "seed"]),
        [
            gauge,
            panel,
            period,
            seed,
            ("History", 14, "clock", "id"),
            ("Lumped NSE", 18, "nse_lumped", "nse"),
            ("Routed NSE", 18, "nse_distributed", "nse"),
            ("Lumped bias", 18, "bias_lumped", "pct"),
            ("Routed bias", 18, "bias_distributed", "pct"),
            ("Lumped pass", 18, "passed_lumped", "flag"),
            ("Routed pass", 18, "passed_distributed", "flag"),
        ],
    )
    for files, title, note, first, second, a, b in [
        (
            "transport",
            "Travel in training",
            "Change only the mapping from local runoff to the gauge in the loss. Instant fits the area sum.",
            "Instant",
            "Travel",
            "instant",
            "travel",
        ),
        (
            "gates",
            "Initial memory",
            "Change only the initial forget and input biases of half the cells. Both histories persist.",
            "Slow",
            "Default",
            "slow",
            "default",
        ),
    ]:
        d = pd.concat(
            [
                data(T, f"{files}_{k}")
                for k in ("pilot_101", "pilot_211", "pilot_353", "confirm_101")
            ]
        )
        assert len(d) == 279 and d.updates.eq(7308).all()
        d["solver"] = d["mode"].map(
            {"sv": "Hydraulic", "direct": "Direct", "mc5": "MC 5 min"}
        )
        assert d.solver.notna().all()
        add(
            title,
            note,
            "Each comparison has 7,308 updates. Lag is in hours. Direct sums local runoff. Hydraulic uses the full channel. MC 5 min uses the comparison channel.",
            d.sort_values(["gauge", "period", "seed", "solver"]),
            [
                gauge,
                panel,
                period,
                seed,
                ("Output", 16, "solver", "id"),
                (first + " NSE", 18, "nse_" + a, "nse"),
                (second + " NSE", 18, "nse_" + b, "nse"),
                (first + " lag", 17, "lag_h_" + a, "lag"),
                (second + " lag", 17, "lag_h_" + b, "lag"),
                (first + " bias", 18, "bias_pct_" + a, "pct"),
                (second + " bias", 18, "bias_pct_" + b, "pct"),
                (first + " pass", 18, "passed_" + a, "flag"),
                (second + " pass", 18, "passed_" + b, "flag"),
            ],
        )
    pairs = data(T, "paired_final")
    assert len(pairs) == 57 and pairs.gauge.nunique() == 33
    branches = []
    for key, name in [
        ("lumped", "Lumped"),
        ("instant", "Direct fit then route"),
        ("screen", "Travel at 1.000"),
        ("regional", "Regional at 0.995"),
    ]:
        part = pairs[["gauge", "period", "panel", "seed", "valid"]].copy()
        part["model"] = name
        for value in ("nse", "bias", "pass", "lag"):
            part[value] = pairs.get(f"{key}_{value}", float("nan"))
        branches.append(part)
    add(
        "Regional sensitivity",
        "WY2012 at 14 passes. Compare both hydraulic calibrations with direct and lumped training.",
        "All distributed outputs pass through the same nonlinear channel. Factors refer to training only. Lag is in hours and omitted for the lumped control.",
        pd.concat(branches, ignore_index=True).sort_values(
            ["gauge", "seed"], kind="stable"
        ),
        [
            gauge,
            panel,
            period,
            seed,
            ("Observed h", 18, "valid", "num"),
            ("Method", 28, "model", "id"),
            ("NSE", 18, "nse", "nse"),
            ("Volume bias", 18, "bias", "pct"),
            ("Lag (h)", 16, "lag", "lag"),
            ("Qualifies", 16, "pass", "flag"),
        ],
    )
    guide(wb, apps)
    wb.save(PATH)
    loaded = load_workbook(PATH)
    assert loaded.sheetnames == ["Read me"] + [k for k, _ in apps]
    for sheet in loaded.worksheets[1:]:
        assert sheet.freeze_panes == "B5"
        assert all(
            isinstance(row[0], str) and len(row[0]) == 8
            for row in sheet.iter_rows(min_row=5, values_only=True)
        )
        print(sheet.title, sheet.max_row - 4)
    loaded.close()


if __name__ == "__main__":
    main()
