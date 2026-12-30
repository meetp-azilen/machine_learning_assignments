"""Bronze: TLC zone lookup and the official NYC zone boundaries used for the map."""
import json
from pathlib import Path

import polars as pl

from src.ingestion.download import Manifest, fetch
from src.utils.config import Config


def validate_zones(path: Path) -> int:
    zones = pl.read_csv(path)
    missing = {"LocationID", "Borough", "Zone", "service_zone"} - set(zones.columns)
    if missing or zones.is_empty():
        raise ValueError(f"not a zone lookup file: missing {sorted(missing)}, {zones.height} rows")
    return zones.height


def validate_shapes(path: Path) -> int:
    features = json.loads(path.read_text())["features"]
    if not features or "locationid" not in features[0]["properties"]:
        raise ValueError("no zone boundaries in the response")
    return len(features)


def ingest_zones(cfg: Config, manifest: Manifest) -> list[bool]:
    sources = cfg["sources"]
    return [fetch(manifest, "zones", sources["zone_url"], cfg.bronze_zones, validate_zones, cfg["http"]),
            fetch(manifest, "zone_shapes", sources["zone_shapes_url"], cfg.bronze_shapes, validate_shapes, cfg["http"])]
