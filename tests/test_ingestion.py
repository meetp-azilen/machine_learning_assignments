import json

import pytest
import requests

from src.ingestion import download
from src.ingestion.download import IngestError, Manifest, fetch
from src.ingestion.taxi_ingestion import ingest_taxi, validate_taxi
from src.ingestion.weather_ingestion import ingest_weather, validate_weather
from src.pipeline import execute
from tests.conftest import FakeResponse, frame, trip

HTTP = {"timeout_seconds": 1, "attempts": 3}


@pytest.fixture
def replies(monkeypatch):
    """Queue responses or exceptions; returns (queue, waits)."""
    queue, waits = [], []

    def get(*_, **__):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr(download.requests, "get", get)
    monkeypatch.setattr(download.time, "sleep", waits.append)
    return queue, waits


def fetch_json(tmp_path):
    return fetch(Manifest(tmp_path), "weather", "http://test", tmp_path / "w.json", lambda p: len(json.loads(p.read_text())), HTTP)


def test_retries_rate_limit_and_timeout_then_succeeds(tmp_path, replies):
    queue, waits = replies
    queue += [FakeResponse(status=429, headers={"Retry-After": "7"}), requests.Timeout("slow"), FakeResponse(b"[1, 2]")]
    assert fetch_json(tmp_path) is True
    assert waits == [7, 2]
    assert Manifest(tmp_path).entries["w.json"]["rows"] == 2


@pytest.mark.parametrize("bad", [requests.Timeout("slow"), FakeResponse(b"<html>error page</html>"), FakeResponse(status=503)])
def test_gives_up_and_leaves_no_file(tmp_path, replies, bad):
    replies[0].extend([bad] * 3)
    with pytest.raises(IngestError, match="after 3 attempts"):
        fetch_json(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_unpublished_month_fails_at_once(tmp_path, replies):
    queue, waits = replies
    queue.append(FakeResponse(status=403))
    with pytest.raises(IngestError, match="HTTP 403"):
        fetch_json(tmp_path)
    assert waits == []


def test_failed_refresh_keeps_the_existing_file(tmp_path, replies):
    (tmp_path / "w.json").write_text("[9]")  # not in the manifest, so a download is attempted
    replies[0].extend([requests.ConnectionError("down")] * 3)
    with pytest.raises(IngestError):
        fetch_json(tmp_path)
    assert (tmp_path / "w.json").read_text() == "[9]"


def test_existing_files_are_reused_and_damaged_ones_replaced(cfg, sources):
    manifest = Manifest(cfg.path("bronze"))
    cfg.path("bronze").mkdir(parents=True)
    assert ingest_taxi(cfg, manifest, "2024-03") and ingest_weather(cfg, manifest, "2024-03")
    assert len(sources.calls) == 2
    assert not ingest_taxi(cfg, Manifest(cfg.path("bronze")), "2024-03")
    assert len(sources.calls) == 2
    cfg.bronze_taxi("2024-03").write_bytes(b"truncated")
    assert ingest_taxi(cfg, manifest, "2024-03")
    assert validate_taxi(cfg.bronze_taxi("2024-03")) > 0


def test_validators_reject_bad_files(tmp_path):
    path = tmp_path / "file"
    frame([trip("2024-03-01 00:00:00")]).drop("fare_amount").write_parquet(path)
    with pytest.raises(ValueError, match="fare_amount"):
        validate_taxi(path)
    frame([trip("2024-03-01 00:00:00")]).clear().write_parquet(path)
    with pytest.raises(ValueError, match="no rows"):
        validate_taxi(path)
    path.write_text(json.dumps({"hourly": {"time": ["a", "b"], "temperature_2m": [1], "precipitation": [0, 0], "snowfall": [0, 0]}}))
    with pytest.raises(ValueError, match="differ in length"):
        validate_weather(path)


def test_missing_source_files_stop_the_run(cfg):
    assert execute("transform", cfg) == 1
    record = json.loads((cfg.path("logs") / "pipeline_runs.jsonl").read_text())
    assert record["status"] == "failed" and "make ingest" in record["error"]
