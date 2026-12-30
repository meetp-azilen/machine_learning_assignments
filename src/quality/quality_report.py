"""Data quality report, rewritten by every run that performs checks. History is in logs/pipeline_runs.jsonl."""
import html

import polars as pl

from src.eda.common import page, table_html
from src.quality.anomalies import anomaly_examples, anomaly_summary, before_and_after, open_silver
from src.utils.config import Config


def write_quality_report(cfg: Config, run: dict) -> None:
    with open_silver(cfg) as con:
        summary, examples, comparison = anomaly_summary(con, cfg), anomaly_examples(con, cfg), before_and_after(con)
        months = pl.DataFrame(con.execute("""select source_month, count(*), count(*) filter (reject_reason is null),
            count(*) filter (reject_reason is not null),
            100.0 * count(*) filter (reject_reason is not null) / count(*)
            from all_rows group by 1 order by 1""").fetchall(), orient="row",
            schema=["month", "bronze_rows", "kept", "rejected", "percent_rejected"])
    checks = pl.DataFrame([{k: r[k] for k in ("layer", "category", "check", "failing_rows")}
                           | {"result": "PASS" if r["passed"] else "FAIL", "detail": r["detail"]} for r in run["validation"]])
    failed = checks.filter(pl.col("result") == "FAIL").height
    verdict = (f'<p class="bad">{failed} of {checks.height} checks failed. Gold was not updated by this run.</p>' if failed
               else f"<p>All {checks.height} checks passed.</p>")
    body = f"<p>Run {html.escape(run['run_id'])}, started {html.escape(run['started_at'])}</p>{verdict}" + "".join([
        "<h2>Row accounting</h2>", table_html("Every bronze row is either kept or rejected", months),
        "<h2>Checks</h2>", table_html("Automated checks", checks),
        "<h2>Anomalies</h2><p>A rejected row has one reason, the first rule it met. A kept trip can carry several flags, "
        "so flagged counts overlap.</p>", table_html("Anomalies by type", summary),
        "<h2>Before and after cleaning</h2>", table_html("The same statistics at each step", comparison),
        "<h2>Example records</h2>", table_html("First two rows of each type, in file order", examples)])
    path = cfg.path("reports") / "data_quality_report.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page("Data quality report", body))
