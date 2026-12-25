"""Verify the adaptive spatial split and decision independently of GPU training."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_coastal

    return train_coastal


def metrics(output, gauge, nse=0.5, bias=0):
    path = output / "metrics.csv"
    path.write_text(
        "period,usgs_id,status,hours,valid,nse,volume_bias_pct\n"
        f"test,{gauge},ok,5856,5856,0.95,0\n"
        f"train,{gauge},ok,35064,32000,0.25,-10\n"
        f"validation,{gauge},ok,8760,8444,0.15,5\n"
        f"full,{gauge},ok,49680,46300,{nse},{bias}\n"
    )
    return path


def transfer(run, case, gauge, nse=0.5):
    """Publish synthetic results without invoking training or forecast commands."""
    case.parent.mkdir(parents=True, exist_ok=True)
    case.write_text("{}")
    output = run / f"transfer-{gauge}"
    output.mkdir(parents=True)
    metrics(output, gauge, nse)
    (output / "predictions.csv").write_text("test predictions")
    source = {"fingerprint": "fixed", "routing_device": "cuda:0"}
    (run / "study.json").write_text(json.dumps(source))
    record = {
        "run": str(run),
        "case": str(case),
        "best": {"epoch": 18},
        "fit_signature": "fixed",
        "routing_device": "cuda",
        "input_sha256": {str(case): hashlib.sha256(case.read_bytes()).hexdigest()},
        "output_sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("metrics.csv", "predictions.csv")
        },
    }
    (output / "provenance.json").write_text(json.dumps(record))
    return output


def test_order_uses_only_prior_holdouts(driver):
    plan = driver.read(driver.PLAN)
    schedule = list(driver.rounds(plan))
    assert [len(cases) for cases, _ in schedule[:3]] == [2, 12, 13]
    for i, (inputs, target) in enumerate(schedule):
        assert target == plan["holdouts"][i]
        assert set(plan["holdouts"][:i]) <= set(inputs)
        assert not set(plan["holdouts"][i:]).intersection(inputs)
    plan["additional"].append(plan["holdouts"][-1])
    with pytest.raises(ValueError, match="distinct"):
        list(driver.rounds(plan))


@pytest.mark.parametrize(
    "nse,bias,expected",
    [
        (0.5, -25, True),
        (0.61, 25, True),
        (0.49, 0, False),
        (0.9, -25.1, False),
        (0.51, 26.0, False),
    ],
)
def test_decision_uses_full_record_and_both_tests(
    driver, tmp_path, nse, bias, expected
):
    plan = driver.read(driver.PLAN)
    gauge = plan["holdouts"][0]
    path = metrics(tmp_path, gauge, nse, bias)
    assert driver.score(tmp_path, gauge, plan)["passed"] is expected
    with pytest.raises(ValueError, match="reserved station"):
        driver.score(tmp_path, "wrong", plan)
    path.write_text(path.read_text().replace(f"{nse},{bias}", "nan,0"))
    with pytest.raises(ValueError, match="Nonfinite"):
        driver.score(tmp_path, gauge, plan)


@pytest.mark.parametrize(
    "old,new",
    [
        ("validation,", "test,"),
        ("ok,8760", "constant,8760"),
        ("35064,32000", "35064,2"),
        ("5856,5856", "5856,5857"),
        ("49680,46300", "49680,46299"),
        ("0.95,0", "nan,0"),
    ],
)
def test_invalid_period_cannot_trigger_next_fit(driver, tmp_path, old, new):
    plan = driver.read(driver.PLAN)
    gauge = plan["holdouts"][0]
    path = metrics(tmp_path, gauge)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        driver.score(tmp_path, gauge, plan)


@pytest.mark.parametrize("changed", ["case.json", "metrics.csv", "predictions.csv"])
def test_rerun_checks_inputs_and_results(driver, tmp_path, changed):
    case = tmp_path / "case.json"
    output = transfer(tmp_path, case, "11141280")
    best = {"epoch": 18}
    driver.confirm_output(tmp_path, case, output, best)
    path = case if changed == "case.json" else output / changed
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        driver.confirm_output(tmp_path, case, output, best)


@pytest.mark.parametrize("field,value", [("run", "/other"), ("routing_device", "cpu")])
def test_rerun_requires_same_run_and_cuda(driver, tmp_path, field, value):
    case = tmp_path / "case.json"
    output = transfer(tmp_path, case, "11141280")
    path = output / "provenance.json"
    path.write_text(json.dumps({**driver.read(path), field: value}))
    with pytest.raises(ValueError, match="frozen fit"):
        driver.confirm_output(tmp_path, case, output, {"epoch": 18})


def test_exhaustion_then_append_preserves_decision(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "train", lambda *args: {"epoch": 18})
    monkeypatch.setattr(
        driver, "run_command", lambda *args: pytest.fail("No subprocess")
    )
    plan = driver.read(driver.PLAN)
    first, second = plan["holdouts"][:2]
    plan["holdouts"] = [first]
    run = tmp_path / "coast_30_pair"
    transfer(run, driver.case(tmp_path, first), first, nse=0.35)
    assert driver.schedule(plan, tmp_path, tmp_path) == driver.EXHAUSTED
    original = (run / "decision.json").read_bytes()
    plan["holdouts"].append(second)
    next_run = tmp_path / "coast_30_round_02"
    transfer(next_run, driver.case(tmp_path, second), second, nse=0.6)
    assert driver.schedule(plan, tmp_path, tmp_path) == 0
    assert original == (run / "decision.json").read_bytes()
    assert driver.read(next_run / "decision.json")["passed"]
    plan["minimum_nse"] = 0.25
    with pytest.raises(ValueError, match="Changed plan"):
        driver.schedule(plan, tmp_path, tmp_path)


def test_cuda_resume_command_and_routing_fallback(driver, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "run_command", lambda cmd, log: calls.append(cmd))
    (tmp_path / "latest.pt").touch()
    (tmp_path / "history.csv").write_text(
        "epoch,validation_loss,routing_device\n1,0.5,cuda:0\n2,0.4,cpu\n"
    )
    cases = [tmp_path / "first", tmp_path / "second"]
    with pytest.raises(ValueError, match="CUDA routing"):
        driver.train(tmp_path, cases, 2)
    assert calls == [
        [
            "-m",
            "neuralngen.distributed",
            "train",
            *cases,
            tmp_path,
            "--device",
            "cuda",
            "--epochs",
            "2",
            "--resume",
        ]
    ]


def test_one_driver_per_runs_directory(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "schedule", lambda *args: 0)
    args = ["--runs", str(tmp_path), "--data", str(tmp_path)]
    with (tmp_path / ".coastal.lock").open("a") as lock:
        driver.fcntl.flock(lock, driver.fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already running"):
            driver.main(args)
    assert driver.main(args) == 0


def test_new_round_keeps_selection_and_audits_training_scales(
    driver, tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(driver, "run_command", lambda cmd, log: calls.append(cmd))
    path = tmp_path / "history.csv"
    rows = (
        "epoch,validation_loss,routing_device,training_scale\n"
        "1,0.1,cuda:0,gauge\n2,0.4,cuda:0,pooled_depth\n"
    )
    path.write_text(rows)
    (tmp_path / "best.json").write_text('{"epoch": 1}')
    assert driver.train(tmp_path, [], 2, 1)["epoch"] == 1
    assert calls[0][-2:] == ["--pooled-depth-after", "1"]
    path.write_text(rows.replace("pooled_depth", "gauge"))
    with pytest.raises(ValueError, match="residual schedule"):
        driver.train(tmp_path, [], 2, 1)


@pytest.mark.parametrize("success", [1, 2, 3, None])
def test_coastal_sequence_stops_and_switches_only_after_two_fits(
    driver, tmp_path, monkeypatch, success
):
    plan = driver.read(driver.PLAN)
    plan["holdouts"] = plan["holdouts"][:3]
    fake_data = tmp_path / "data"
    calls = []
    expected = [(2, None), (12, None), (13, 22)]
    count = success or len(expected)

    def simulated_train(run, cases, epochs, switch):
        i = len(calls)
        calls.append((len(cases), switch))
        assert epochs == 30
        assert all(driver.case(fake_data, g) in cases for g in plan["holdouts"][:i])
        assert all(driver.case(fake_data, g) not in cases for g in plan["holdouts"][i:])
        target = plan["holdouts"][i]
        transfer(
            run,
            driver.case(fake_data, target),
            target,
            nse=0.55 if success == i + 1 else 0.4,
        )
        return {"epoch": 18}

    monkeypatch.setattr(driver, "train", simulated_train)
    status = driver.schedule(plan, fake_data, tmp_path)
    assert status == (0 if success else driver.EXHAUSTED)
    assert calls == expected[:count]
    for i, path in enumerate(sorted(tmp_path.glob("coast_30*/decision.json")), 1):
        decision = driver.read(path)
        assert decision["passed"] == (success == i)
        assert decision.get("pooled_depth_after") == expected[i - 1][1]


def test_study_closes_without_replaying_or_scoring_unused_reserves(
    driver, tmp_path, monkeypatch
):
    plan = driver.read(driver.PLAN)
    assert plan["holdouts"] == ["11141280", "11132500", "11143000"]
    original = dict(plan, holdouts=plan["holdouts"] + ["11136600", "11113500"])
    data = tmp_path / "data"
    for n, station in enumerate(plan["holdouts"], 1):
        name = "coast_30_pair" if n == 1 else f"coast_30_round_{n:02d}"
        transfer(tmp_path / name, driver.case(data, station), station, nse=0.2)
    monkeypatch.setattr(driver, "train", lambda *args: {"epoch": 18})
    monkeypatch.setattr(
        driver, "run_command", lambda *args: pytest.fail("New evaluation")
    )
    assert driver.schedule(plan, data, tmp_path) == driver.EXHAUSTED
    saved = tmp_path / "coast_30_round_03/decision.json"
    record = driver.read(saved)
    saved.write_text(json.dumps(dict(record, rule=original)))
    before = saved.read_bytes()
    assert driver.schedule(plan, data, tmp_path) == driver.EXHAUSTED
    assert saved.read_bytes() == before
    assert not (tmp_path / "coast_30_round_04").exists()
    altered = dict(plan, holdouts=plan["holdouts"][:2] + ["11113500"])
    with pytest.raises(ValueError, match="Changed plan"):
        driver.schedule(altered, data, tmp_path)
