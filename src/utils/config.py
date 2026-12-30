"""Load config/config.yaml and build every path the pipeline uses."""
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
NY = "America/New_York"


def month_bounds(month: str) -> tuple[date, date]:
    """First day of the month and first day of the next one."""
    start = date.fromisoformat(f"{month}-01")
    return start, (start + timedelta(days=32)).replace(day=1)


@dataclass
class Config:
    settings: dict
    root: Path = ROOT
    months: list[str] = field(init=False)

    def __post_init__(self):
        self.months = sorted(set(self.settings["months"]))
        for month in self.months:
            month_bounds(month)  # fail early on a malformed month

    def __getitem__(self, key):
        return self.settings[key]

    def path(self, name: str) -> Path:
        return self.root / self.settings["paths"][name]

    def bronze_taxi(self, month: str) -> Path:
        return self.path("bronze") / "taxi" / f"month={month}" / f"yellow_tripdata_{month}.parquet"

    def bronze_weather(self, month: str) -> Path:
        return self.path("bronze") / "weather" / f"month={month}" / f"weather_{month}.json"

    @property
    def bronze_zones(self) -> Path:
        return self.path("bronze") / "zones" / "taxi_zone_lookup.csv"

    @property
    def bronze_shapes(self) -> Path:
        return self.path("bronze") / "zones" / "taxi_zones.geojson"

    def silver(self, dataset: str, month: str) -> Path:
        return self.path("silver") / dataset / f"month={month}" / "data.parquet"

    @property
    def silver_zones(self) -> Path:
        return self.path("silver") / "zones" / "data.parquet"


def load_config(path: Path = ROOT / "config" / "config.yaml") -> Config:
    return Config(yaml.safe_load(path.read_text()))
