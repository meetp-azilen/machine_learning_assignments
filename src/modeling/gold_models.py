"""Gold: build the star schema in a new database file and publish it only if every check passes."""
import logging
import os
from pathlib import Path

from src.quality.validations import failures, validate_gold
from src.utils.config import ROOT, Config
from src.utils.db import connect

log = logging.getLogger("gold")
TABLES = ["fact_trips", "dim_zone", "dim_date", "dim_hour", "dim_weather", "dim_payment_type", "agg_hourly_demand"]


class QualityError(RuntimeError):
    pass


def _build(cfg: Config, path: Path) -> None:
    def files(dataset):
        paths = [cfg.silver(dataset, month) for month in cfg.months]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing silver partitions, run `make transform`: {missing}")
        return "read_parquet([" + ", ".join(f"'{p}'" for p in paths) + "])"

    with connect(path) as con:
        con.execute(f"create temp view silver_trips as select * from {files('taxi')}")
        con.execute(f"create temp view silver_weather as select * from {files('weather')}")
        con.execute(f"create temp view silver_zones as select * from read_parquet('{cfg.silver_zones}')")
        con.execute("create temp table holidays as select unnest(?::date[]) as holiday", [cfg["holidays"]])
        con.execute("create temp table peak_hours as select unnest(?::int[]) as peak_hour", [cfg["peak_hours"]])
        con.execute((ROOT / "sql" / "gold_models.sql").read_text())


def build_gold(cfg: Config) -> tuple[dict, list[dict]]:
    """Return (row counts, check results). On any failure the live database is left exactly as it was."""
    live = cfg.path("warehouse")
    candidate = live.with_name("candidate.duckdb")
    live.parent.mkdir(parents=True, exist_ok=True)
    candidate.unlink(missing_ok=True)  # left behind only if an earlier run was killed
    try:
        _build(cfg, candidate)
        with connect(candidate, read_only=True) as con:
            results = validate_gold(con, cfg)
            counts = {t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in TABLES}
        if failures(results):
            raise QualityError("Gold not published; failed checks: "
                               + "; ".join(f"{r['check']} ({r['failing_rows']})" for r in failures(results)))
        os.replace(candidate, live)
    finally:
        candidate.unlink(missing_ok=True)
        candidate.with_name(candidate.name + ".wal").unlink(missing_ok=True)
    log.info("published %s: %s", live.name, counts)
    return counts, results
