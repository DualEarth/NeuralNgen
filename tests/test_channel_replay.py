"""Replay a synthetic confluence across the daylight-saving fall transition."""

import hashlib
import os
import struct
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from neuralngen.distributed import deployment
from neuralngen.distributed.data import Domain
from neuralngen.distributed.deployment import (
    load_bmi_runoff,
    replay_native,
    route_native,
)
from neuralngen.distributed.fabric import Network

_DEPTH = "land_surface_water__runoff_depth"
_FLOW = "land_surface_water__runoff_volume_flux"


def _write_job(root, domain, mm, *, offsets=False):
    root.mkdir()
    for i, name in enumerate(domain.network.divide_ids):
        times = domain.times if offsets else domain.times.tz_convert(None)
        frame = pd.DataFrame(
            {
                "Time Step": np.arange(len(times)),
                "Time": times,
                _DEPTH: mm[i] / 1000,
                _FLOW: mm[i] * domain.network.area_km2[i] / 3.6,
            }
        )
        if i == 1:  # CSV exports may include other fields, or a different order.
            frame = frame.assign(other=1)[["Time", _FLOW, "Time Step", "other", _DEPTH]]
        frame.to_csv(root / f"{name}.csv", index=False, lineterminator="\r\n")
    (root / "nex-3_output.csv").write_text("nexus aggregation is intentionally ignored")


@pytest.fixture
def job(tmp_path):
    net = Network(
        divide_ids=("cat-1", "cat-10", "cat-3"),
        downstream=(2, 2, -1),
        area_km2=(5.0, 7.0, 10.0),
        length_m=(900.0, 1400.0, 2400.0),
        width_m=(6.0, 8.0, 14.0),
        slope=(0.0004, 0.0007, 0.001),
        manning_n=(0.03, 0.035, 0.04),
        reach_ids=("wb-1", "wb-2", "wb-3"),
        nexus_ids=("nex-3", "nex-3", "nex-4"),
    )
    times = pd.date_range("2020-11-01 04:00", periods=9, freq="h", tz="UTC").tz_convert(
        "America/Chicago"
    )
    # The channel replay has no dependency on weather or static LSTM tensors.
    domain = Domain(net, times, torch.empty(0), torch.empty(0))
    mm = np.array(
        [
            [0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            [1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        ]
    )
    out = tmp_path / "outputs"
    _write_job(out, domain, mm)
    return domain, out, mm


def _check(blocks, expected, times):
    local, routed = expected
    dates = blocks[0].times.append([x.times for x in blocks[1:]])
    assert (dates == times.tz_convert(None)).all()
    assert torch.equal(torch.cat([x.local_mm_h for x in blocks], 1), local)
    assert torch.equal(
        torch.cat([x.result.discharge for x in blocks], 1), routed.discharge
    )
    assert torch.equal(torch.cat([x.result.residual for x in blocks]), routed.residual)
    assert sum(b.result.steps for b in blocks) == routed.steps
    for actual, expected_state in zip(blocks[-1].result.state, routed.state):
        assert torch.equal(actual, expected_state)


def test_block_boundaries_and_eager_parity(job):
    domain, out, mm = job
    expected = route_native(domain, out)
    assert torch.equal(expected[0], torch.from_numpy(mm))
    blocks = list(replay_native(domain, out, hours_per_chunk=4))
    assert [len(b.times) for b in blocks] == [4, 4, 1]
    _check(blocks, expected, domain.times)


def test_partial_replay_resumes_with_new_chunk_length(job, tmp_path):
    domain, out, _ = job
    path = tmp_path / "partial"
    first = next(replay_native(domain, out, hours_per_chunk=5))
    first.save(path)
    with pytest.raises(FileExistsError):
        first.save(path)
    tail = list(replay_native(domain, out, hours_per_chunk=2, resume=path))
    _check([first, *tail], route_native(domain, out), domain.times)
    tail[-1].save(tmp_path / "complete")
    next(replay_native(domain, out)).save(tmp_path / "continuous")
    assert (tmp_path / "complete").read_bytes() == (
        tmp_path / "continuous"
    ).read_bytes()
    with pytest.raises(ValueError, match="contiguous"):
        next(replay_native(domain, out, resume=tmp_path / "complete"))


def test_two_native_jobs_preserve_storage_and_signed_momentum(job, tmp_path):
    domain, out, mm = job
    # The last and first rows on either side have the same local clock hour.
    a, b = [
        replace(domain, times=domain.times[part])
        for part in (slice(0, 3), slice(3, None))
    ]
    assert a.times[-1].hour == b.times[0].hour
    _write_job(tmp_path / "a", a, mm[:, :3], offsets=True)
    _write_job(tmp_path / "b", b, mm[:, 3:], offsets=True)
    blocks = list(replay_native(a, tmp_path / "a", hours_per_chunk=2))
    assert blocks[-1].result.state.depth.sum() > 0
    path = tmp_path / "warm"
    blocks[-1].save(path)
    blocks.extend(replay_native(b, tmp_path / "b", resume=path, hours_per_chunk=4))
    _check(blocks, route_native(domain, out), domain.times)
    for delta in (-1, 1):
        shifted = replace(b, times=b.times + pd.Timedelta(hours=delta))
        with pytest.raises(ValueError, match="contiguous"):
            next(replay_native(shifted, tmp_path / "b", resume=path))


def test_caller_edits_leave_state_and_snapshot_intact(job, tmp_path):
    domain, out, _ = job
    it = replay_native(domain, out, hours_per_chunk=5)
    first = next(it)
    first.local_mm_h.fill_(0)
    first.result.state.depth.fill_(float("nan"))
    first.result.state.velocity.fill_(float("inf"))
    first.save(tmp_path / "snapshot")
    tail = next(it)
    other = next(replay_native(domain, out, resume=tmp_path / "snapshot"))
    _, routed = route_native(domain, out)
    for b in (tail, other):
        assert torch.equal(b.result.discharge, routed.discharge[:, 5:])


def test_prefix_must_match_even_when_depth_and_discharge_are_consistent(job, tmp_path):
    domain, out, _ = job
    path = tmp_path / "restart"
    next(replay_native(domain, out, hours_per_chunk=3)).save(path)
    file = out / "cat-1.csv"
    frame = pd.read_csv(file)
    frame.loc[1, [_DEPTH, _FLOW]] *= 2
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match="prefix"):
        next(replay_native(domain, out, resume=path))


def test_rejects_changed_geometry_ids_or_topology(job, tmp_path):
    domain, out, _ = job
    path = tmp_path / "restart"
    next(replay_native(domain, out, hours_per_chunk=2)).save(path)
    net = domain.network
    changes = [
        {"area_km2": (6.0, 7.0, 10.0)},
        {"width_m": (7.0, 8.0, 14.0)},
        {"length_m": (980.0, 1400.0, 2400.0)},  # same number of cells
        {"length_m": (1980.0, 1400.0, 2400.0)},
        {"slope": (0.002, 0.0007, 0.001)},
        {"manning_n": (0.032, 0.035, 0.04)},
        {"divide_ids": net.divide_ids[::-1]},
        {"reach_ids": net.reach_ids[::-1]},
        {"nexus_ids": ("nex-5", "nex-5", "nex-6")},
        {"downstream": (1, 2, -1), "nexus_ids": ("nex-2", "nex-3", "nex-4")},
    ]
    for fields in changes:
        altered = replace(domain, network=replace(net, **fields))
        with pytest.raises(ValueError, match="network|size"):
            next(replay_native(altered, out, resume=path))


def test_rejects_corrupt_or_nonphysical_checkpoint(job, tmp_path):
    domain, out, _ = job
    path = tmp_path / "restart"
    next(replay_native(domain, out, hours_per_chunk=3)).save(path)
    record = path.read_bytes()
    for bad in [record[:-1], record + b"junk", record[:16] + bytes(20) + record[36:]]:
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="size or checksum"):
            next(replay_native(domain, out, resume=path))
    # Even a properly checksummed record must respect the physical state.
    for offset, value in [
        (deployment._HEADER.size, -1.0),
        (-8, -1.0),
        (-16, float("nan")),
    ]:
        payload = bytearray(record[:-32])
        struct.pack_into("<d", payload, offset, value)
        path.write_bytes(payload + hashlib.sha256(payload).digest())
        with pytest.raises(ValueError, match="checkpoint state"):
            next(replay_native(domain, out, resume=path))


@pytest.mark.parametrize(
    ("field", "bad", "message"),
    [
        ("Time Step", 1, "misaligned"),
        ("Time Step", 3, "misaligned"),
        ("Time", "2020-11-01 05:00:00", "misaligned"),
        ("Time", "2020-11-01 06:30:00", "misaligned"),
        ("Time", "2020-11-01 06:00:00.0000001", "misaligned"),
        ("Time", "2020-11-01 07:00:00+00:60", "misaligned"),
        (_DEPTH, -1.0, "Invalid native"),
        (_FLOW, float("inf"), "Invalid native"),
        (_DEPTH, "NaN", "Invalid native"),
        (_FLOW, 10.0, "area"),
    ],
)
def test_rejects_invalid_native_fields(job, field, bad, message):
    domain, out, _ = job
    path = out / "cat-1.csv"
    frame = pd.read_csv(path, dtype=str)
    frame.loc[2, field] = str(bad)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_bmi_runoff(domain, out)


def test_file_structure_and_late_error_detection(job):
    domain, out, _ = job
    path = out / "cat-1.csv"
    lines = path.read_text().splitlines()
    for altered in [
        lines[:-1],
        lines + [lines[-1]],
        lines[:-1] + [lines[-1] + ",extra"],
    ]:
        path.write_text("\n".join(altered) + "\n")
        it = replay_native(domain, out, hours_per_chunk=5)
        assert len(next(it).times) == 5
        with pytest.raises(ValueError, match="misaligned"):
            next(it)
    path.write_text(lines[0].replace(_DEPTH, _FLOW) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_bmi_runoff(domain, out)
    path.rename(path.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError):
        next(replay_native(domain, out))


def test_rejects_aliased_output_paths(job):
    domain, out, _ = job
    duplicate = out / "cat-10.csv"
    duplicate.rename(out / "moved.csv")
    os.link(out / "cat-1.csv", duplicate)
    net = replace(domain.network, area_km2=(5.0, 5.0, 10.0))
    with pytest.raises(ValueError, match="Duplicate native catchment"):
        load_bmi_runoff(replace(domain, network=net), out)


def test_rejects_files_modified_during_replay(job):
    domain, out, _ = job
    it = replay_native(domain, out, hours_per_chunk=3)
    next(it)
    with (out / "cat-3.csv").open("a") as stream:
        stream.write("extra row\n")
    with pytest.raises(ValueError, match="changed"):
        next(it)


def test_invalid_domain_and_chunk_size(job):
    domain, out, _ = job
    for hours in [False, 0, -1, 1.5]:
        with pytest.raises(ValueError, match="hours_per_chunk"):
            next(replay_native(domain, out, hours_per_chunk=hours))
    for times in [
        domain.times[:0],
        domain.times.delete(3),
        domain.times.insert(3, domain.times[2]),
    ]:
        with pytest.raises(ValueError, match="Empty|continuous"):
            next(replay_native(replace(domain, times=times), out))
    net = replace(domain.network, divide_ids=("../cat-1", "cat-10", "cat-3"))
    with pytest.raises(ValueError, match="Unsafe"):
        load_bmi_runoff(replace(domain, network=net), out)


def test_cli_replay_publishes_all_files_together_and_can_retry(
    job, tmp_path, monkeypatch
):
    from neuralngen.distributed.__main__ import _route

    domain, out, _ = job
    destination = tmp_path / "results"

    def fail_checkpoint(*args):
        raise OSError("No space for checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(deployment.ReplayBlock, "save", fail_checkpoint)
        with pytest.raises(OSError, match="space"):
            _route(domain, out, destination, None)
    assert not destination.exists()
    _route(domain, out, destination, None)
    expected = {path.name: path.read_bytes() for path in destination.iterdir()}
    assert set(expected) == {"predictions.csv", "outlet.csv", "channel.bin"}
    with pytest.raises(FileExistsError):
        _route(domain, out, destination, None)
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == expected


def test_cli_midnight_tail_retains_hourly_timestamp_format(job, tmp_path, monkeypatch):
    from neuralngen.distributed import __main__ as cli

    domain, _, mm = job
    dates = pd.date_range("2020-02-29 22:00", periods=3, freq="h", tz="UTC")
    domain = replace(domain, times=dates)
    _write_job(tmp_path / "raw", domain, mm[:, :3])

    def two_hours(*args, **kwargs):
        return replay_native(*args, hours_per_chunk=2, **kwargs)

    monkeypatch.setattr(cli, "replay_native", two_hours)
    destination = tmp_path / "routed"
    cli._route(domain, tmp_path / "raw", destination, None)
    for name in ("predictions.csv", "outlet.csv"):
        column = pd.read_csv(destination / name)["time"]
        assert (pd.to_datetime(column, utc=True).drop_duplicates().array == dates).all()
        assert column.iloc[-1] == "2020-03-01 00:00:00"


def test_compound_checkpoint_and_shared_outlet_accounting(job, tmp_path):
    from neuralngen.distributed.__main__ import _route
    from neuralngen.distributed.fabric import CompoundSection
    from neuralngen.distributed.routing import SaintVenant

    domain, out, mm = job
    section = CompoundSection(
        bankfull_depth_m=(0.1, 0.12, 0.15),
        top_width_m=(8.0, 10.0, 16.0),
        floodplain_width_m=(12.0, 14.0, 24.0),
        floodplain_n=(0.045, 0.05, 0.06),
    )
    net = replace(
        domain.network,
        section=section,
        downstream=(2, -1, -1),
        nexus_ids=("nex-3", "tnx-0", "tnx-0"),
    )
    domain = replace(domain, network=net)
    first = next(replay_native(domain, out, hours_per_chunk=2))
    solver = SaintVenant(net)
    assert (first.result.state.depth > solver.bank).any()
    checkpoint = tmp_path / "first.bin"
    first.save(checkpoint)
    tail = next(replay_native(domain, out, resume=checkpoint))
    expected = route_native(domain, out)
    _check([first, tail], expected, domain.times)
    for name in section.__dataclass_fields__:
        before = getattr(section, name)
        section2 = replace(section, **{name: (before[0] * 1.1, *before[1:])})
        different = replace(domain, network=replace(net, section=section2))
        with pytest.raises(ValueError, match="geometry"):
            next(replay_native(different, out, resume=checkpoint))

    _route(domain, out, tmp_path / "results", None)
    totals = pd.read_csv(tmp_path / "results/outlet.csv")
    np.testing.assert_allclose(
        totals.outlet_m3s, expected[1].discharge[1:].sum(0), atol=1e-12, rtol=1e-12
    )
    incoming = (mm * np.array(net.area_km2)[:, None]).sum(0) / 3.6
    np.testing.assert_allclose(
        totals.total_lateral_m3s, incoming, atol=1e-12, rtol=1e-12
    )
    remaining = solver.storage(tail.result.state).item()
    assert abs(remaining + 3600 * (totals.outlet_m3s.sum() - incoming.sum())) < 1e-7
