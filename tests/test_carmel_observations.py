"""Exercise the Carmel observation adapter offline against the training reader."""

import gzip
import json
from datetime import date
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pandas as pd
import pytest

from neuralngen.distributed.data import _records

START = date(2023, 11, 5)
STOP = date(2023, 11, 6)


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import carmel_observations

    return carmel_observations


def _document(gauge):
    features = []
    # The repeated 01:00 local clock corresponds to two distinct UTC hours.
    for offset, values in (("-07:00", [1, 2, 3, 4]), ("-08:00", [0, 0, 0, 0])):
        for minute, value in enumerate(values):
            features.append(
                {
                    "properties": {
                        "monitoring_location_id": "USGS-" + gauge,
                        "time_series_id": "example-" + gauge,
                        "parameter_code": "00060",
                        "statistic_id": "00011",
                        "unit_of_measure": "ft^3/s",
                        "approval_status": "Approved",
                        "qualifier": None,
                        "time": f"2023-11-05T01:{15 * minute:02d}:00{offset}",
                        "value": str(value),
                    }
                }
            )
    return {
        "features": features,
        "links": [],
        "numberReturned": len(features),
        "timeStamp": "2026-01-01T00:00:00Z",
    }


def test_hourly_observations_across_dst_and_cache(adapter, tmp_path, monkeypatch):
    def download(url):
        assert "2023-11-05T00:00:00Z%2F2023-11-05T23:59:59Z" in url
        gauge = url.split("USGS-")[1][:8]
        return json.dumps(_document(gauge)).encode()

    monkeypatch.setattr(adapter, "_download", download)
    adapter.prepare(tmp_path, START, STOP)
    path = tmp_path / "observations.csv"
    q = _records(path, "location_id", ["discharge_m3s"]).discharge_m3s.unstack(
        "location_id"
    )
    assert q.columns.tolist() == ["nex-3326496", "wb-3326500"]
    assert q.index.equals(pd.date_range(START, periods=24, freq="h"))
    assert q.count().tolist() == [2, 2]
    assert q.iloc[8].tolist() == pytest.approx([2.5 * 0.028316846592] * 2)
    assert q.iloc[9].tolist() == [0.0, 0.0]
    before = path.read_bytes()
    monkeypatch.setattr(adapter, "_download", lambda _: pytest.fail("expected cache"))
    adapter.prepare(tmp_path, START, STOP)
    assert path.read_bytes() == before


def test_legacy_links_survive_observation_refresh(adapter, tmp_path, monkeypatch):
    data, run = tmp_path / "data", tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(
        adapter,
        "_download",
        lambda url: json.dumps(_document(url.split("USGS-")[1][:8])).encode(),
    )
    adapter.prepare(data, START, STOP)
    for name in ("raw_usgs", "observations.csv", "observations.json"):
        (run / name).symlink_to(data / name, target_is_directory=name == "raw_usgs")
    before = (data / "observations.csv").read_bytes()
    (data / "observations.csv").write_text("stale")
    monkeypatch.setattr(adapter, "_download", lambda _: pytest.fail("expected cache"))
    adapter.prepare(run, START, STOP)
    assert (data / "observations.csv").read_bytes() == before
    for name in ("observations.csv", "observations.json"):
        assert (run / name).is_symlink()
        assert (run / name).samefile(data / name)
    (run / "observations.json").unlink()
    with pytest.raises(ValueError, match="one data directory"):
        adapter.prepare(run, START, STOP)


@pytest.mark.parametrize(
    "change",
    [
        {"time": "2023-11-05T08:41:00Z"},
        {"time": "2023-11-05T08:45:00.000001Z"},
        {"approval_status": "Provisional"},
        {"qualifier": ["ESTIMATED"]},
        {"value": "-999999"},
        {"value": None},
        {"value": "inf"},
        None,
    ],
)
def test_one_unusable_sample_masks_the_whole_hour(adapter, change):
    document = _document("11143200")
    if change is None:
        document["features"].pop(3)
        document["numberReturned"] -= 1
    else:
        document["features"][3]["properties"].update(change)
    flow, report = adapter._hourly(document, "11143200", START, STOP)
    assert pd.isna(flow.iloc[8]) and flow.iloc[9] == 0
    assert report["complete_hours"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        ({"time": "2023-11-05T01:15:00-07:00"}, "Duplicate"),
        ({"time": "2023-11-06T00:00:00Z"}, "out-of-range"),
        ({"time": "2023-11-05T08:00:00"}, "offset"),
        ({"unit_of_measure": "m^3/s"}, "unit_of_measure"),
        ({"monitoring_location_id": "USGS-11143250"}, "monitoring_location"),
        ({"parameter_code": "00065"}, "parameter_code"),
        ({"time_series_id": "different"}, "Ambiguous"),
    ],
)
def test_unexpected_metadata_or_grid_fails(adapter, change, message):
    document = _document("11143200")
    document["features"][0]["properties"].update(change)
    with pytest.raises(ValueError, match=message):
        adapter._hourly(document, "11143200", START, STOP)


def test_truncated_api_result_is_rejected(adapter):
    document = _document("11143200")
    document["links"] = [{"rel": "next"}]
    with pytest.raises(ValueError, match="incomplete"):
        adapter._hourly(document, "11143200", START, STOP)


def test_cached_year_is_trimmed_to_exclusive_stop(adapter, tmp_path, monkeypatch):
    cache = tmp_path / "raw_usgs"
    cache.mkdir()
    gauge = "11143200"
    document = _document(gauge)
    after = dict(document["features"][0]["properties"], time="2023-11-06T00:00:00Z")
    document["features"].append({"properties": after})
    document["numberReturned"] += 1
    path = cache / f"{gauge}_2023-11-05_2024-11-05.json.gz"
    path.write_bytes(gzip.compress(json.dumps(document).encode()))
    monkeypatch.setattr(adapter, "_download", lambda _: pytest.fail("expected cache"))
    q, report = adapter._station(tmp_path, gauge, START, STOP)
    assert len(q) == 24
    assert q.index[-1] == pd.Timestamp("2023-11-05T23:00:00Z")
    source = report["sources"][0]
    assert source["selected_samples"] == 8
    assert source["response_samples"] == 9


def test_dense_station_retries_short_intervals_and_reuses_cache(
    adapter, tmp_path, monkeypatch
):
    """A station may switch to five-minute telemetry halfway through a year."""
    start, stop = date(2023, 1, 1), date(2024, 1, 1)
    requests = []

    def download(url):
        requests.append(url)
        doc = _document("11111500")
        if len(requests) == 1:
            doc["links"] = [{"rel": "next"}]
        else:
            day = url.split("datetime=")[1][:10]
            for feature, minute in zip(doc["features"], range(0, 40, 5)):
                feature["properties"]["time"] = f"{day}T00:{minute:02d}:00Z"
            extra = dict(doc["features"][0]["properties"], time=f"{day}T00:45:00Z")
            doc["features"].append({"properties": extra})
            doc["numberReturned"] += 1
        return json.dumps(doc).encode()

    monkeypatch.setattr(adapter, "_download", download)
    (tmp_path / "raw_usgs").mkdir()
    q, report = adapter._station(tmp_path, "11111500", start, stop)
    assert len(requests) == 4
    assert len(q) == 8760 and q.count() == 3
    assert q.dropna().index.month.tolist() == [1, 5, 9]
    assert (q.dropna() == (1 + 4 + 0 + 1) / 4 * adapter.CFS_TO_CMS).all()
    assert len(report["sources"]) == 3
    monkeypatch.setattr(adapter, "_download", lambda url: pytest.fail(url))
    replay, metadata = adapter._station(tmp_path, "11111500", start, stop)
    pd.testing.assert_series_equal(q, replay)
    assert metadata == report


@pytest.mark.parametrize(
    "retry, pause",
    [("19", 20), ("Thu, 01 Jan 1970 00:00:19 GMT", 20), (None, 61), ("bad", 61)],
)
def test_rate_limit_pauses_other_stations_before_retry(
    adapter, monkeypatch, retry, pause
):
    elapsed = []

    def now():
        return sum(elapsed)

    monkeypatch.setattr(adapter, "_resume_at", 0)
    monkeypatch.setattr(adapter, "_request_spacing", 0)
    monkeypatch.setattr(
        adapter, "time", SimpleNamespace(monotonic=now, time=now, sleep=elapsed.append)
    )
    calls = []

    def request(req, timeout):
        calls.append(now())
        if len(calls) == 1:
            raise HTTPError(
                req.full_url, 429, "Too many requests", {"Retry-After": retry}, None
            )
        response = BytesIO(b"data")
        response.headers = {}
        return response

    monkeypatch.setattr(adapter, "urlopen", request)
    assert adapter._download(adapter.API) == b"data"
    assert calls == [0, pause]
    # Concurrent replies can extend the wait. A shorter reply cannot cancel it.
    adapter._pause_for_limit("30")
    adapter._pause_for_limit("2")
    assert adapter._download(adapter.API) == b"data"
    assert calls[-1] == pause + 31
    assert adapter._download(adapter.API) == b"data"
    assert calls[-1] == pause + 31 + adapter._RECOVERY_SECONDS
    assert elapsed == [pause, 31, adapter._RECOVERY_SECONDS]


def test_fractional_extra_reading_preserves_the_four_grid_values(adapter):
    doc = _document("11143200")
    extra = dict(
        doc["features"][0]["properties"],
        time="2023-11-05T08:07:47.028947+00:00",
        value="9999",
    )
    doc["features"].append({"properties": extra})
    doc["numberReturned"] += 1
    flow, report = adapter._hourly(doc, "11143200", START, STOP)
    assert flow.iloc[8] == pytest.approx(2.5 * adapter.CFS_TO_CMS)
    assert report["off_grid_samples"] == 1
    assert report["complete_hours"] == 2
