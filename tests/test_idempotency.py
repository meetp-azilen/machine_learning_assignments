from src.pipeline import execute
from src.utils.db import connect, query
from tests.conftest import MARCH, trip

STAGES = ("ingest", "transform", "gold")
TABLES = ["fact_trips", "dim_zone", "dim_date", "dim_hour", "dim_weather", "dim_payment_type", "agg_hourly_demand"]


def snapshot(cfg) -> dict:
    """Row count and an order-independent hash of the full contents of every table."""
    with connect(cfg.path("warehouse"), read_only=True) as con:
        return {t: query(con, f"select count(*), sum(hash(t)::hugeint)::varchar from {t} as t").row(0) for t in TABLES}


def test_second_run_changes_nothing(cfg, sources):
    assert [execute(s, cfg) for s in STAGES] == [0, 0, 0]
    first, calls = snapshot(cfg), len(sources.calls)
    assert [execute(s, cfg) for s in STAGES] == [0, 0, 0]
    assert snapshot(cfg) == first
    assert len(sources.calls) == calls  # nothing was downloaded again


def test_reprocessing_one_month_replaces_only_that_month(cfg, sources):
    assert [execute(s, cfg) for s in STAGES] == [0, 0, 0]
    february = cfg.silver("taxi", "2024-02").read_bytes()
    before = snapshot(cfg)["fact_trips"][0]
    sources.taxi["2024-03"] = MARCH + [trip("2024-03-20 08:00:00")]
    cfg.bronze_taxi("2024-03").unlink()
    assert execute("ingest", cfg, ["2024-03"]) == execute("transform", cfg, ["2024-03"]) == execute("gold", cfg) == 0
    assert snapshot(cfg)["fact_trips"][0] == before + 1
    assert cfg.silver("taxi", "2024-02").read_bytes() == february
