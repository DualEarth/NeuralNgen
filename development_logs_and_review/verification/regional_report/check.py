"""Verify station roles, key report totals and deliverable integrity offline."""

import re
from pathlib import Path
from subprocess import check_output

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = HERE.parent / "regional_trials"
V = HERE.parent / "regional_replay"
CONFIG = ROOT.parent / "configs/owp_snow"
REPORT = ROOT / "regional_training_report.md"


def table(name, directory=T):
    return pd.read_csv(directory / f"{name}.csv", dtype={"gauge": str, "gauge_id": str})


def outcomes(src):
    history = table("scores", V)
    assert set(history.gauge) == src and len(history) == 492
    pairs = history.groupby(["pass_count", "gauge", "period"])
    assert pairs.size().eq(2).all()
    for col in ["valid", "mean_obs", "max_obs"]:
        assert pairs[col].nunique().eq(1).all()
    eligible = (history.nse >= 0.50) & (history.bias_pct.abs() <= 25)
    assert history.passed.eq(eligible).all()
    assert history[history["mode"] == "routed"].groupby(
        ["period", "pass_count"]
    ).passed.sum().tolist() == [18, 30, 36, 5, 7, 10]
    e = table("endpoints", HERE)
    assert len(e) == 33 and e.gauge.is_unique and set(e.gauge) < src
    assert (e.nse_change > 0).sum() == 28
    assert e.groupby("period").passed_decade.sum().tolist() == [9, 5]
    for suffix in ("short", "decade"):
        assert (
            ((e[f"nse_{suffix}"] >= 0.5) & (e[f"bias_pct_{suffix}"].abs() <= 25))
            .eq(e[f"passed_{suffix}"])
            .all()
        )
    warm = table("probe_memory").query('period=="WY2012"')
    assert set(warm.gauge) == set(e[e.period == "probe"].gauge)
    assert warm.passed_short.eq(warm.passed_long).all()
    actual = table("workflow")
    assert len(actual) == 52 and set(actual.gauge) <= src
    chosen = actual[actual.selected]
    assert chosen.pass_count.eq(14).all()
    assert chosen.groupby("period").passed.sum().tolist() == [7, 2, 2]
    assert actual[actual.period == "probe"].selected.all()
    signal = table("workflow_signal")
    assert len(signal) == 112 and signal.area_without_positive_signal_pct.eq(0).all()
    bmi = table("workflow_bmi")
    assert bmi.pass_count.eq(14).all() and bmi.hours.sum() == 841536
    assert bmi.state_checks.sum() == 5016 and bmi.max_abs_mm_h.max() < 3.341e-6
    handoff = table("transfer_bmi_pilot")
    assert handoff.reset_detected_hours.eq(168).all()
    assert set(bmi.digest) == set(handoff.digest) and bmi.digest.nunique() == 1
    calendar = table("whole_calendar")
    divides = table("whole_divides")
    assert len(calendar) == 522 and len(divides) == 2348
    assert divides.divide_id.is_unique and set(divides.gauge_id) == src
    assert np.all(np.diff(calendar.active_to_date) >= 0)
    assert (
        calendar.active_to_date.iloc[-1] == divides.positive_signal_windows.gt(0).sum()
    )
    print(
        "Verified paired station roles, observation support, skill counts, training signals and OWP parity."
    )


def experiments(src):
    ids = table("polygon_area", HERE.parent / "regional_inputs")
    assert set(ids.gauge) == src and ids["divide"].is_unique and len(ids) == 2348
    assert ids.polygon_valid.all() and ids.divide_error_pct.abs().max() < 1e-10
    assert sorted(ids[ids.area_warning].reach) == ["wb-3320003", "wb-3320014"]
    difference = ids.flowpath_km2 - ids.divide_km2
    # Two flowpath fields in the same basin offset each other. Elsewhere
    # sub-square-metre differences remain after summing the original fields.
    assert abs(difference[ids.area_warning].sum()) < 1e-10
    assert (
        difference[~ids.area_warning].abs() / ids.divide_km2[~ids.area_warning]
    ).max() < 1e-6
    assert (1e6 * difference.groupby(ids.gauge).sum().abs()).max() < 1.0
    valid = table("repeated_replay")
    assert (
        len(valid) == 16
        and valid.max_abs_cms.count() == 8
        and valid.max_abs_cms.max() <= 1e-13
    )
    timed = table("workflow_timing")
    assert len(timed) == 48 and timed.serial_nse.gt(timed.direct_nse).all()
    np.testing.assert_allclose(timed.serial_nse, timed.nse, atol=1e-8, rtol=1e-8)
    assert timed.max_validation_m3_s_difference.max() < 1.2e-13

    # Reconstruct pilot decisions from the measurements instead of selecting
    # the final checkpoint by its index.
    workflow = table("workflow").query('period=="future"').copy()
    workflow["qualified"] = workflow.nse.ge(0.5) & workflow.volume_bias_pct.abs().le(25)
    workflow["abs_bias"] = workflow.volume_bias_pct.abs()
    rank = workflow.groupby("pass_count").agg(
        qualifying=("qualified", "sum"),
        nse=("nse", "median"),
        bias=("abs_bias", "median"),
    )
    rank = rank.sort_values(
        ["qualifying", "nse", "bias"], ascending=[False, False, True], kind="stable"
    )
    assert rank.index.tolist() == [14, 7, 10] and rank.qualifying.tolist() == [2, 2, 1]
    assert workflow[workflow.selected].pass_count.unique().tolist() == [rank.index[0]]
    # Paired contrasts have one common seed over disjoint source panels.
    same = {}
    for field in ("transport", "gates"):
        pairs = pd.concat(
            [
                table(f"{field}_{tag}")
                for tag in ("pilot_101", "pilot_211", "pilot_353", "confirm_101")
            ]
        )
        assert len(pairs) == 279 and pairs.updates.eq(7308).all()
        assert set(pairs.gauge) < src
        z = (
            pairs.query('seed==101 and mode=="sv"')
            .set_index(["period", "gauge"])
            .sort_index()
        )
        assert z.index.is_unique and len(z) == 53
        same[field] = z
    a, b = same["transport"], same["gates"]
    pd.testing.assert_index_equal(a.index, b.index)
    for c in ("nse", "bias_pct", "passed", "lag_h", "valid", "mean_obs", "max_obs"):
        np.testing.assert_allclose(a[c + "_travel"], b[c + "_default"], rtol=0, atol=0)
    assert a.loc["future"].absolute_lag_gain.gt(0).sum() == 15
    assert a.loc["probe"].absolute_lag_gain.gt(0).sum() == 10
    assert b.groupby(level="period").passed_slow.sum().tolist() == [15, 7, 3]
    assert b.groupby(level="period").passed_default.sum().tolist() == [13, 9, 5]
    replay = table("replay_updates")
    assert len(replay) == 28 and replay.loss_difference.eq(0).all()
    assert replay.clip_count_change.eq(0).all()
    for k in ("screen", "workflow"):
        assert replay.loc[
            replay.response == k, f"max_abs_vs_{k}"
        ].dropna().tolist() == [0.0]
    c = table("controller_effect")
    for k in ("screen", "workflow"):
        assert c[f"{k}_flow_change_pct"].max() < 0.00388
        assert c[f"{k}_base_passed"].eq(c[f"{k}_new_passed"]).all()
    repeated = table("controller_seeds")
    assert len(repeated) == 60 and set(repeated.seed) == {101, 211, 353}
    assert set(repeated.gauge) == set(c.gauge)
    assert repeated.groupby(["gauge", "period"]).seed.nunique().eq(3).all()

    final = table("paired_final")
    assert len(final) == 57 and set(final.gauge) < src and final.gauge.nunique() == 33
    assert not final.duplicated(["gauge", "seed"]).any()
    for arm in ["lumped", "instant", "screen", "regional"]:
        eligible = (final[f"{arm}_nse"] >= 0.5) & (final[f"{arm}_bias"].abs() <= 25)
        assert eligible.eq(final[f"{arm}_pass"]).all()
    assert final.loc[final.panel == "pilot"].groupby(
        "period"
    ).regional_pass.sum().tolist() == [6, 4]

    common = final[final.seed == 101]
    assert common.gauge.is_unique
    expected = {
        "future": (20, [7, 4, 9, 7], 0.445, 27.5, 0.5, 7, 8),
        "probe": (13, [3, 2, 5, 4], 0.274, 27.3, 1.0, 11, 9),
    }
    for part, (n, counts, efficiency, bias, lag, improved, closer) in expected.items():
        data = common[common.period == part]
        assert len(data) == n
        assert [
            data[f"{arm}_pass"].sum()
            for arm in ("lumped", "instant", "screen", "regional")
        ] == counts
        assert round(data.regional_nse.median(), 3) == efficiency
        assert round(data.regional_bias.abs().median(), 1) == bias
        assert data.regional_lag.median() == lag
        assert (data.regional_nse > data.lumped_nse).sum() == improved
        assert (data.regional_bias.abs() < data.lumped_bias.abs()).sum() == closer

    swap = table("storm_swap_divides")
    assert len(swap) == 1856 and set(swap.gauge) < src
    z = swap.query('step==100 and method=="layers" and not flip_before')
    original = z[~z.flip_future].set_index("divide").sort_index()
    other = z[z.flip_future].set_index("divide").sort_index()
    pd.testing.assert_index_equal(original.index, other.index)
    assert len(original) == 116 and original.nse_gain.gt(0).sum() == 103
    assert set(original.loc[original.nse_gain < 0, "gauge"]) == {"08082700"}
    for frame in [original, other]:
        assert frame.groupby("gauge").weight.sum().sub(1).abs().max() < 1e-8
    np.testing.assert_allclose(
        (original.weight * original.future_rain_mm).groupby(original.gauge).sum(),
        (other.weight * other.future_rain_mm).groupby(other.gauge).sum(),
        rtol=1e-8,
    )
    event = table("april_event")
    assert len(event) == 184 and event["divide"].nunique() == 23
    total = (
        (event.weight * event.storm_rain_mm)
        .groupby([event.case, event.pass_count])
        .sum()
    )
    np.testing.assert_allclose(total, 108.7, rtol=1e-8)
    print(
        "Verified basin polygons, rank, replay, paired checkpoints and controlled rainfall."
    )


def book(src):
    wb = load_workbook(ROOT / "regional_scorebook.xlsx")
    assert len(wb.sheetnames) == 19
    n = 0
    for i, ws in enumerate(wb.worksheets[1:], 14):
        link = wb.active.cell(i, 1).hyperlink
        assert link.location == f"'{ws.title}'!A1"
        assert ws.auto_filter.ref and ws.freeze_panes == "B5"
        assert ws.cell(4, 1).value == "Gauge"
        for row in ws.iter_rows(min_row=5):
            assert row[0].value in src, (ws.title, row[0].value)
            assert not any(x.data_type in ("f", "e") for x in row)
            n += 1
    assert n == 3593
    print("Verified", len(wb.sheetnames), "worksheets and", n, "station rows.")


def document():
    raw = REPORT.read_text()
    assert "—" not in raw and raw.count("```") % 2 == 0
    titles = re.findall(r"^#{1,2} (.+)$", raw, flags=re.MULTILINE)
    assert len(set(titles)) == len(titles)
    targets = re.findall(r"\]\(([^)]+)\)", raw)
    for ref in targets:
        dest = ROOT / ref.partition("#")[0]
        assert dest.exists(), ref
    pages = (
        check_output(["pdftotext", str(REPORT.with_suffix(".pdf")), "-"])
        .decode()
        .strip()
        .split("\f")
    )
    assert len(pages) > len(titles) == 55
    assert all("\ufffd" not in page and "\u2014" not in page for page in pages)
    front = " ".join(" ".join(pages[: -len(titles)]).split())
    for key in (
        "970,368",
        "593,267 of 593,294",
        "Twelve of 20 withheld gauges",
        "NextGen runs the selected LSTM",
    ):
        assert key in front, key
    destinations = check_output(
        ["pdfinfo", "-dests", str(REPORT.with_suffix(".pdf"))]
    ).decode()
    for i in range(1, len(titles) + 1):
        number = len(pages) - len(titles) + i
        assert re.search(
            rf'^ *{number} +\[.*"diagnostic{i}\.2"', destinations, re.MULTILINE
        ), i
    pages = pages[-len(titles) :]
    guide = re.findall(r"^\| (\d+)–(\d+) \|", raw, flags=re.MULTILINE)
    assert [k for lo, hi in guide for k in range(int(lo), int(hi) + 1)] == list(
        range(3, len(pages) + 1)
    )
    for title, page in zip(titles, pages, strict=True):
        assert "".join(title.split()) in "".join(page.split()), title
        assert "\ufffd" not in page
    print(
        "Verified",
        len(pages),
        "appendix pages and",
        len(targets),
        "linked Markdown files.",
    )


if __name__ == "__main__":
    src = set((CONFIG / "train.txt").read_text().split())
    targets = set((CONFIG / "holdout.txt").read_text().split())
    assert not src & targets
    # The operational manifest can exclude members of the requested list.
    src = set(table("scores", V).gauge) & src
    assert len(src) == 41
    outcomes(src)
    experiments(src)
    book(src)
    document()
