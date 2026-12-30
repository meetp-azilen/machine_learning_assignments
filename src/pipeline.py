"""Command line entry point: python -m src.pipeline {ingest,transform,quality,gold,eda,run} [--month YYYY-MM]"""
import argparse
import logging
import sys

from src.ingestion.download import Manifest
from src.ingestion.taxi_ingestion import ingest_taxi
from src.ingestion.weather_ingestion import ingest_weather
from src.ingestion.zone_ingestion import ingest_zones
from src.modeling.gold_models import QualityError, build_gold
from src.quality.validations import failures, validate_gold, validate_silver
from src.transformations.taxi_cleaning import load_refunds, transform_taxi
from src.transformations.weather_processing import transform_weather, transform_zones
from src.utils.config import Config, load_config
from src.utils.db import connect
from src.utils.logging_config import RunRecord, setup_logging

log = logging.getLogger("pipeline")


def ingest(cfg: Config, run: RunRecord, months: list[str]) -> None:
    cfg.path("bronze").mkdir(parents=True, exist_ok=True)
    manifest = Manifest(cfg.path("bronze"))
    downloaded = ingest_zones(cfg, manifest)
    for month in months:
        downloaded += [ingest_taxi(cfg, manifest, month), ingest_weather(cfg, manifest, month)]
    run.data |= {"files_downloaded": sum(downloaded), "files_reused": len(downloaded) - sum(downloaded),
                 "source_files": sorted(manifest.entries)}


def transform(cfg: Config, run: RunRecord, months: list[str]) -> None:
    transform_zones(cfg)
    if not any(cfg.bronze_taxi(m).exists() for m in months):
        raise FileNotFoundError(f"No bronze taxi files for {months}: run `make ingest` first")
    refunds = load_refunds(cfg)
    run.data["months"] = {}
    for month in months:
        run.data["months"][month] = transform_taxi(cfg, month, refunds) | {"weather_hours": transform_weather(cfg, month)}
    for total in ["rows_ingested", "rows_transformed", "rows_rejected", "rows_flagged"]:
        run.data[total] = sum(m[total] for m in run.data["months"].values())


def check_silver(cfg: Config, run: RunRecord) -> None:
    run.data["validation"] = validate_silver(cfg)
    if failures(run.data["validation"]):
        raise QualityError(f"{len(failures(run.data['validation']))} silver checks failed; gold not built")


def gold(cfg: Config, run: RunRecord) -> None:
    counts, results = build_gold(cfg)
    run.data |= {"rows_loaded_gold": counts, "validation": run.data.get("validation", []) + results}


def quality(cfg: Config, run: RunRecord) -> None:
    """Re-check silver and the live database without changing either."""
    run.data["validation"] = validate_silver(cfg)
    if cfg.path("warehouse").exists():
        with connect(cfg.path("warehouse"), read_only=True) as con:
            run.data["validation"] += validate_gold(con, cfg)
    else:
        run.data["warnings"].append("gold database not built yet; only silver was checked")
    if failures(run.data["validation"]):
        raise QualityError(f"{len(failures(run.data['validation']))} checks failed")


def report_quality(cfg: Config, run: RunRecord) -> None:
    from src.quality.quality_report import write_quality_report
    write_quality_report(cfg, run.data)


def eda(cfg: Config) -> None:
    from src.eda.report import write_eda_report
    write_eda_report(cfg)


def execute(command: str, cfg: Config, months: list[str] | None = None) -> int:
    setup_logging(cfg.path("logs"))
    months = months or cfg.months
    try:
        with RunRecord(cfg.path("logs"), command) as run:
            log.info("run %s: %s %s", run.data["run_id"], command, months)
            if command in ("ingest", "run"):
                run.stage("ingest", ingest, cfg, run, months)
            if command in ("transform", "run"):
                run.stage("transform", transform, cfg, run, months)
            try:
                if command == "quality":
                    run.stage("quality", quality, cfg, run)
                if command in ("gold", "run"):
                    run.stage("silver checks", check_silver, cfg, run)
                    run.stage("gold", gold, cfg, run)
            finally:
                if run.data.get("validation"):  # a failed run needs its report most
                    run.stage("quality report", report_quality, cfg, run)
            if command in ("eda", "run"):
                run.stage("eda", eda, cfg)
    except Exception as error:
        log.error("%s failed: %s", command, error, exc_info=not isinstance(error, (QualityError, FileNotFoundError)))
        return 1
    log.info("%s finished in %ss", command, run.data["execution_seconds"])
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["ingest", "transform", "quality", "gold", "eda", "run"])
    parser.add_argument("--month", action="append", metavar="YYYY-MM",
                        help="ingest or transform only this configured month; repeatable")
    args = parser.parse_args()
    config = load_config()
    if set(args.month or []) - set(config.months):
        parser.error(f"--month must be one of {config.months}; add new months to config/config.yaml")
    sys.exit(execute(args.command, config, args.month))
