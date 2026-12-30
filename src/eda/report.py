"""Run every analysis and write the standalone EDA report."""
import html
import logging

from plotly.offline import get_plotlyjs

from src.eda import geographical_analysis, profiling, revenue_analysis, statistical_analysis, temporal_analysis, weather_analysis
from src.eda.common import open_warehouse, page
from src.utils.config import Config

log = logging.getLogger("eda")
RECOMMENDATIONS = [
    "Schedule supply by weekday and hour first. The daily cycle moves demand far more than weather does.",
    "Use the matched weather figures for planning, and only where the interval excludes zero.",
    "Keep trips with no passenger count in every demand figure, and ask the data provider why their share is growing.",
    "Load at least a full year before training a forecasting model, so that it sees every season and more storms.",
    "Add app-based trip records before drawing conclusions about total travel demand: a fall in taxi trips may be a move to another service."]


def run_analyses(cfg: Config) -> dict[str, list]:
    with open_warehouse(cfg) as con:
        return {
            "Dataset overview and profiling": profiling.analyse_sources(cfg),
            "Data quality": profiling.analyse_quality(cfg),
            "Time": temporal_analysis.analyse(cfg, con),
            "Geography": geographical_analysis.analyse(cfg, con),
            "Revenue": revenue_analysis.analyse(cfg, con),
            "Weather impact": weather_analysis.analyse(cfg, con),
            "Statistics": statistical_analysis.analyse(cfg, con),
            "Forecasting readiness": [statistical_analysis.forecasting(cfg, con)]}


def write_eda_report(cfg: Config) -> None:
    sections = run_analyses(cfg)
    links = "".join(f'<a href="#s{i}">{html.escape(name)}</a>' for i, name in enumerate(sections))
    headlines = [a.headline for group in sections.values() for a in group if a.headline]
    body = [f"<p>Yellow taxi trips and hourly weather, {cfg.months[0]} to {cfg.months[-1]}. Every figure is computed from the ingested data when the report is built.</p>",
            f"<nav>{links}<a href='#end'>Recommendations</a></nav>", "<h2>Executive summary</h2><ol>",
            *[f"<li>{html.escape(h)}</li>" for h in headlines], "</ol>",
            "<p>The weather findings show association, not cause.</p>",
            f"<script>{get_plotlyjs()}</script>"]
    for i, (name, group) in enumerate(sections.items()):
        body.append(f'<h2 id="s{i}">{html.escape(name)}</h2>' + "\n".join(a._repr_html_() for a in group))
    limits = dict.fromkeys(a.limitations for group in sections.values() for a in group if a.limitations)
    body.append('<h2 id="end">Recommendations and limitations</h2><h3>Recommendations</h3><ul>' + "".join(f"<li>{html.escape(r)}</li>" for r in RECOMMENDATIONS)
                + f"</ul><h3>Limitations</h3><p>Each section lists its own limitations ({len(limits)} in total). The main ones: three winter months, one weather point for the whole city, "
                  "few heavy rain and snow days, and completed yellow taxi trips only.</p>")
    path = cfg.path("reports") / "eda_report.html"
    path.write_text(page("NYC taxi and weather: exploratory analysis", "\n".join(body)))
    log.info("wrote %s", path)
