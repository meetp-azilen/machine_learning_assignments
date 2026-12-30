from datetime import datetime

import polars as pl
import pytest

from src.transformations.taxi_cleaning import FLAGS, clean_trips, flag_list, refund_totals, standardise
from src.transformations.weather_processing import categorise, clean_zones, parse_weather, process_weather
from src.utils.config import load_config
from tests.conftest import MARCH, frame, trip, weather_payload

LIMITS = load_config()["thresholds"]
WEATHER = load_config()["weather"]


def clean(rows, month="2024-03"):
    raw = frame(rows)
    return clean_trips(raw, month, LIMITS, refund_totals(raw.filter(pl.col("total_amount") < 0)))


@pytest.fixture(scope="module")
def march():
    return clean(MARCH)


def flags_at(kept, pickup):
    row = kept.filter(pl.col("pickup_at") == datetime.fromisoformat(pickup)).row(0, named=True)
    return {f for f in FLAGS if row[f]}


def test_every_row_is_kept_or_rejected_once(march):
    kept, rejected = march
    assert kept.height + rejected.height == len(MARCH)
    assert set(kept["source_row"]) | set(rejected["source_row"]) == set(range(len(MARCH)))


def test_reject_reasons(march):
    assert dict(march[1]["reject_reason"].value_counts().iter_rows()) == {
        "exact_duplicate": 1, "negative_total": 3, "end_before_start": 1, "zero_duration": 1, "wrong_month": 1, "negative_distance": 1,
        "missing_required_value": 1}


@pytest.mark.parametrize("pickup, expected", [
    ("2024-03-05 08:00:00", set()), ("2024-03-05 09:00:00", {"is_refunded"}), ("2024-03-07 09:00:00", {"is_missing_passenger_info"}),
    ("2024-03-07 10:00:00", {"is_negative_fare"}), ("2024-03-07 11:00:00", {"is_zero_fare"}), ("2024-03-07 12:00:00", {"is_duration_outlier"}),
    ("2024-03-08 08:00:00", {"is_distance_outlier"}), ("2024-03-08 09:00:00", {"is_duration_outlier", "is_distance_outlier"}),
    ("2024-03-08 10:00:00", {"is_zero_distance"}), ("2024-03-08 11:00:00", {"is_invalid_passenger_count"}), ("2024-03-08 12:00:00", {"is_extreme_fare"})])
def test_flags(march, pickup, expected):
    assert flags_at(march[0], pickup) == expected


def test_flag_list_names_each_reason(march):
    reasons = dict(flag_list(march[0]).select("source_row", "flag_reasons").iter_rows())
    assert reasons[MARCH.index(trip("2024-03-08 09:00:00", 5, trip_distance=10.0))] == "duration_outlier, distance_outlier"


def test_missing_zone_becomes_unknown_and_passenger_count_stays_null(march):
    row = march[0].filter(pl.col("pickup_at") == datetime(2024, 3, 7, 9)).row(0, named=True)
    assert (row["pickup_zone_id"], row["dropoff_zone_id"], row["passenger_count"]) == (264, 264, None)


def test_refund_is_netted_once_when_two_trips_share_an_identity():
    kept, _ = clean([trip("2024-03-05 09:00:00"), trip("2024-03-05 09:00:00", trip_distance=2.5), trip("2024-03-05 09:00:00", total_amount=-13.5)])
    assert sorted(kept["net_revenue"]) == [0.0, 13.5]


def test_types_and_columns_are_standardised():
    raw = frame([trip("2024-03-05 09:00:00")])
    result = standardise(raw.with_columns(pl.col("passenger_count").cast(pl.Float64), new_fee=pl.lit(1.0)).drop("Airport_fee"))
    assert result.schema["passenger_count"] == pl.Int16 and "new_fee" not in result.columns and result["airport_fee"].item() is None
    with pytest.raises(ValueError, match="trip_distance"):
        standardise(raw.drop("trip_distance"))


def test_empty_file_gives_empty_outputs():
    kept, _ = clean(MARCH[:1])
    empty_kept, empty_rejected = clean_trips(frame(MARCH[:1]).clear(), "2024-03", LIMITS, refund_totals(frame(MARCH[:1]).clear()))
    assert empty_kept.is_empty() and empty_rejected.is_empty() and empty_kept.columns == kept.columns


def test_duration_across_both_clock_changes():
    spring, _ = clean([trip("2024-03-10 01:50:00", 75)])
    assert spring["duration_min"].item() == 15
    # 01:50 to 01:05 on the wall clock is 15 minutes when 1 am repeats, not a trip that ends before it starts.
    autumn, rejected = clean([trip("2024-11-03 01:50:00", -45)], "2024-11")
    assert rejected.is_empty() and autumn["duration_min"].item() == 15


def test_time_inside_the_skipped_hour_is_moved_on():
    kept, _ = clean([trip("2024-03-10 01:55:00", 10)])
    assert kept["dropoff_at_utc"].item().hour == 7 and kept["duration_min"].item() == 10


def weather(month, rain=None, drop=None):
    end = {"2024-03": "2024-04-01", "2024-11": "2024-12-01"}[month]
    readings = parse_weather(weather_payload(f"{month}-01", end, rain))
    return process_weather(readings.filter(pl.col("hour_utc") != drop) if drop is not None else readings, month, WEATHER)


def test_rain_is_taken_from_the_following_reading_in_local_time():
    march = weather("2024-03", {"2024-03-10T08:00": 3.0})
    wet = march.filter(pl.col("precipitation_mm") > 0)
    assert wet["hour_local"].to_list() == [datetime(2024, 3, 10, 3)] and wet["weather_category"].item() == "Heavy rain"


@pytest.mark.parametrize("month, hours", [("2024-03", 31 * 24 - 1), ("2024-11", 30 * 24 + 1)])
def test_clock_changes_give_one_row_per_real_hour(month, hours):
    result = weather(month)
    assert result.height == hours == result["hour_utc"].n_unique()
    assert result["precipitation_mm"].null_count() == 0


def test_missing_hour_is_unknown_not_clear():
    result = weather("2024-03", drop=pl.datetime(2024, 3, 5, 12, time_zone="UTC"))
    assert result.height == 31 * 24 - 1
    assert result.filter(pl.col("weather_category") == "Unknown")["hour_utc"].dt.hour().to_list() == [11]


def test_weather_categories():
    frame_ = pl.DataFrame({"precipitation_mm": [0.0, 0.1, 2.4, 2.5, 5.0, None], "snowfall_cm": [0.0, 0.0, 0.0, 0.0, 0.1, 0.0]})
    assert frame_.select(c=categorise(WEATHER))["c"].to_list() == ["Clear", "Rainy", "Rainy", "Heavy rain", "Snowy", "Unknown"]


def test_zone_labels():
    raw = pl.DataFrame({"LocationID": [4, 264, 265], "Borough": ["Manhattan", "Unknown", "N/A"], "Zone": ["Alphabet City", "N/A", "Outside of NYC"], "service_zone": ["Yellow Zone", "N/A", "N/A"]})
    assert clean_zones(raw)["borough"].to_list() == ["Manhattan", "Unknown", "Outside NYC"]
