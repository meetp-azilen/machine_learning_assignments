"""A tiny, fully offline copy of the three sources, served by a fake requests.get."""
import copy
import io
import json
from datetime import date, datetime, timedelta

import polars as pl
import pytest
import requests

from src.ingestion import download
from src.utils.config import Config, load_config

ZONES = ('"LocationID","Borough","Zone","service_zone"\n1,"EWR","Newark Airport","EWR"\n100,"Manhattan","Garment District","Yellow Zone"\n'
         '200,"Bronx","Riverdale","Boro Zone"\n264,"Unknown","N/A","N/A"\n265,"N/A","Outside of NYC","N/A"\n')
BASE = {"VendorID": 2, "passenger_count": 1, "trip_distance": 2.0, "RatecodeID": 1, "store_and_fwd_flag": "N", "PULocationID": 100, "DOLocationID": 200,
        "payment_type": 1, "fare_amount": 10.0, "extra": 0.0, "mta_tax": 0.5, "tip_amount": 2.0, "tolls_amount": 0.0, "improvement_surcharge": 1.0,
        "total_amount": 13.5, "congestion_surcharge": 0.0, "Airport_fee": 0.0}


def trip(pickup: str, minutes: float = 10, **changes) -> dict:
    start = datetime.fromisoformat(pickup)
    return BASE | {"tpep_pickup_datetime": start, "tpep_dropoff_datetime": start + timedelta(minutes=minutes)} | changes


def frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("PULocationID", "DOLocationID", "VendorID").cast(pl.Int32), pl.col("tpep_pickup_datetime", "tpep_dropoff_datetime").cast(pl.Datetime("us")))


FEBRUARY = [trip("2024-02-29 23:50:00"), trip("2024-02-10 12:00:00")]
MARCH = [
    trip("2024-03-10 03:30:00"),                                                          # in the rainy hour after the clock change
    trip("2024-03-10 01:50:00", 75),                                                      # spans the change: 15 real minutes
    trip("2024-03-05 08:00:00"), trip("2024-03-05 08:00:00"),                             # exact duplicate
    trip("2024-03-05 09:00:00"), trip("2024-03-05 09:00:00", fare_amount=-10.0, total_amount=-13.5),   # refunded in full
    trip("2024-03-05 10:00:00", fare_amount=-10.0, total_amount=-13.5),                   # refund without a trip
    trip("2024-02-29 23:50:00", fare_amount=-10.0, total_amount=-13.5),                   # refund of the February trip
    trip("2024-03-06 08:00:00", -5), trip("2024-03-06 09:00:00", 0),                      # ends before it starts; no duration
    trip("2002-12-31 23:00:00"),                                                          # wrong month
    trip("2024-03-07 08:00:00", trip_distance=-1.0), trip("2024-03-07 08:30:00", total_amount=None),
    trip("2024-03-07 09:00:00", PULocationID=None, DOLocationID=None, passenger_count=None, payment_type=0),
    trip("2024-03-07 10:00:00", fare_amount=-1.0, total_amount=3.0), trip("2024-03-07 11:00:00", fare_amount=0.0),
    trip("2024-03-07 12:00:00", 420), trip("2024-03-08 08:00:00", 300, trip_distance=150.0),
    trip("2024-03-08 09:00:00", 5, trip_distance=10.0), trip("2024-03-08 10:00:00", trip_distance=0.0),
    trip("2024-03-08 11:00:00", passenger_count=9), trip("2024-03-08 12:00:00", 60, fare_amount=900.0, total_amount=903.5, trip_distance=40.0)]


def weather_payload(start: str, end: str, rain: dict | None = None) -> dict:
    first = datetime.combine(date.fromisoformat(start), datetime.min.time())
    count = ((date.fromisoformat(end) - date.fromisoformat(start)).days + 1) * 24
    times = [(first + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(count)]
    return {"hourly": {"time": times, "temperature_2m": [5.0] * count, "precipitation": [(rain or {}).get(t, 0.0) for t in times], "snowfall": [0.0] * count}}


class FakeResponse:
    def __init__(self, body: bytes = b"", status: int = 200, headers: dict | None = None):
        self.body, self.status_code, self.headers, self.url = body, status, headers or {}, "http://test"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, size):
        yield self.body


class FakeSources:
    """Serves the fixture data. Set .taxi[month] to change a file, and read .calls to count requests."""

    def __init__(self):
        self.taxi, self.calls = {"2024-02": FEBRUARY, "2024-03": MARCH}, []

    def get(self, url, params=None, timeout=None, stream=None):
        self.calls.append(url)
        if "yellow_tripdata" in url:
            buffer = io.BytesIO()
            frame(self.taxi[url[-15:-8]]).write_parquet(buffer)
            return FakeResponse(buffer.getvalue())
        if url.endswith(".csv"):
            return FakeResponse(ZONES.encode())
        if "geojson" in url:
            return FakeResponse(json.dumps({"features": [{"properties": {"locationid": "1"}}]}).encode())
        # 3 mm in the 08:00 UTC reading covers 03:00 to 04:00 New York time on March 10.
        return FakeResponse(json.dumps(weather_payload(params["start_date"], params["end_date"], {"2024-03-10T08:00": 3.0})).encode())


@pytest.fixture
def cfg(tmp_path) -> Config:
    settings = copy.deepcopy(load_config().settings) | {"months": ["2024-02", "2024-03"]}
    return Config(settings, root=tmp_path)


@pytest.fixture
def sources(monkeypatch) -> FakeSources:
    fake = FakeSources()
    monkeypatch.setattr(download.requests, "get", fake.get)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    return fake
