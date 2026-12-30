"""Bronze: Open-Meteo hourly weather, one JSON file per month, in UTC."""
import json
from pathlib import Path

from src.ingestion.download import Manifest, fetch
from src.utils.config import Config, month_bounds

VARIABLES = ["temperature_2m", "precipitation", "snowfall"]


def validate_weather(path: Path) -> int:
    hourly = json.loads(path.read_text())["hourly"]
    lengths = {len(hourly[name]) for name in ["time", *VARIABLES]}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"hourly arrays are empty or differ in length: {lengths}")
    return lengths.pop()


def ingest_weather(cfg: Config, manifest: Manifest, month: str) -> bool:
    start, end = month_bounds(month)
    # end is the first day of the next month: the last local evening falls on the next UTC day.
    params = {"latitude": cfg["sources"]["latitude"], "longitude": cfg["sources"]["longitude"],
              "start_date": start.isoformat(), "end_date": end.isoformat(), "hourly": ",".join(VARIABLES),
              "timezone": "UTC"}
    return fetch(manifest, "weather", cfg["sources"]["weather_url"], cfg.bronze_weather(month), validate_weather,
                 cfg["http"], params)
