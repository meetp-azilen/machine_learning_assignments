"""Build the advanced EDA report and its files: python -m src.eda.advanced.report"""
import html
import logging

import polars as pl
import polars.selectors as cs
from plotly.offline import get_plotlyjs

from src.eda.advanced import data_quality, demand, discoveries, geography, money, statistics, weather
from src.eda.advanced.base import Study, open_study
from src.eda.advanced.insights import LIMITATIONS, MORE_DATA, forecast_features, insights, unexpected
from src.eda.common import PAGE_STYLE, Analysis, table_html
from src.eda.statistical_analysis import forecasting
from src.utils.config import Config, load_config

log = logging.getLogger("eda.advanced")
STYLE = PAGE_STYLE + """
body{max-width:1080px} .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.kpi{border:1px solid #e4e4e4;border-radius:8px;padding:12px 14px} .kpi b{display:block;font-size:24px;line-height:1.2} .kpi span{color:#666;font-size:13px}
nav{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;z-index:5;line-height:1.7}
h2,h3{scroll-margin-top:84px} details{margin:6px 0} summary{cursor:pointer;color:#1b64be;padding:4px 0}
.insight{border-left:3px solid #257de0;padding:2px 0 2px 16px;margin:22px 0} .insight h3{margin:0 0 6px} .insight p{margin:4px 0}
.controls{display:flex;flex-wrap:wrap;gap:10px 16px;margin:12px 0} .controls label{font-size:13px;color:#666} .controls input[type=number]{width:3.5em}
.controls select,.controls input{font:inherit;color:#191919} @media print{nav{position:static}}
"""


def sections(study: Study) -> dict[str, list[Analysis]]:
    """Run everything in order: later sections use numbers found by earlier ones."""
    return {"Data": [*data_quality.profiles(study), data_quality.features(study)], "Quality": data_quality.quality(study), "Anomalies": data_quality.anomalies(study), "Time": demand.analyse(study),
            "Geography and routes": geography.analyse(study), "Revenue, payment and passengers": money.analyse(study), "Weather": weather.analyse(study), "Statistical tests": statistics.analyse(study),
            "Further questions": discoveries.analyse(study), "Forecasting": [forecasting(study.cfg, study.con)]}


def write_exports(study: Study) -> None:
    for name, frame in study.exports.items():
        # Four decimals: enough for any reader, and parallel sums differ only beyond that.
        frame.with_columns(cs.float().round(4)).write_csv(study.cfg.path("reports") / f"{name}.csv")


def bullets(items: list[str], tag: str = "ul") -> str:
    return f"<{tag}>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + f"</{tag}>"


def folded(analysis: Analysis) -> str:
    """The analysis with its tables folded away, so that the text and charts read in one pass."""
    text = analysis._repr_html_()
    for caption, frame in analysis.tables:
        table = table_html(caption, frame)
        text = text.replace(table, f"<details><summary>{html.escape(caption)} ({frame.height} rows)</summary>{table}</details>", 1)
    return text


def insight_html(rank: int, i) -> str:
    rows = [("Observation", i.observation), ("Evidence", i.evidence), ("Interpretation", i.interpretation), ("Business implication", i.implication), ("Recommendation", i.recommendation)]
    return f'<div class="insight"><h3>{rank}. {html.escape(i.title)}</h3>' + "".join(f"<p><b>{k}.</b> {html.escape(v)}</p>" for k, v in rows) + f'<p style="color:#666;font-size:13px">Score {i.total} of 12: relevance {i.scores[0]}, evidence {i.scores[1]}, impact {i.scores[2]}, reliability {i.scores[3]}</p></div>'


def write_markdown(study: Study, ranked: list, surprises: list[str]) -> None:
    lines = ["# Business insights", "", f"NYC yellow taxi trips and weather, {study.facts['first']:%-d %B %Y} to {study.facts['last']:%-d %B %Y}. Written by `python -m src.eda.advanced.report`; do not edit by hand.", "",
             "Each finding is scored from 1 to 3 on business relevance, strength of evidence, operational impact and data reliability. The scores are the author's judgement.", ""]
    for n, i in enumerate(ranked, 1):
        lines += [f"## {n}. {i.title}", "", f"- **Observation:** {i.observation}", f"- **Evidence:** {i.evidence}", f"- **Interpretation:** {i.interpretation}", f"- **Business implication:** {i.implication}", f"- **Recommendation:** {i.recommendation}", f"- **Score:** {i.total} of 12", ""]
    lines += ["## Unexpected discoveries", "", *[f"{n}. {s}" for n, s in enumerate(surprises, 1)], "", "## Limitations", "", *[f"- {i}" for i in LIMITATIONS], "", "## Data that would improve the analysis", "", *[f"- {i}" for i in MORE_DATA], ""]
    (study.cfg.path("reports") / "business_insights.md").write_text("\n".join(lines))


def summary(study: Study, ranked: list) -> str:
    f = study.facts
    tiles = [(f"{f['kept'] / 1e6:.2f}M", "trips analysed"), (f"${f['revenue']['revenue'] / 1e6:,.1f}M", "revenue after refunds"), (f"${f['revenue']['median_per_trip']:.2f}", "median charge per trip"), (f"{f['growth']:+.0%}", "trips per day, first month to last"),
             (f"{f['rain']['flex_trips']['effect']:+.0%}", "Flex Fare trips in rain"), (f"{f['rain']['journey_time']['effect']:+.1%}", "time for the same journey in rain")]
    r = f["rain"]
    return ('<div class="kpis">' + "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in tiles) + "</div>"
            + f"<p><b>What is happening?</b> Demand follows a steady weekly pattern, highest at {f['peak_hour']['hour_key']}:00, and sits in about {f['zones_for_80']} zones. Trips per day rose {f['growth']:.0%} over the quarter. Airport trips are {f['segments']['percent_of_trips'][0]:.0f}% of trips and {f['segments']['percent_of_revenue'][0]:.0f}% of revenue.</p>"
            + f"<p><b>Why might it be happening?</b> Weekday and hour explain {f['explained']['variation_explained'][1]:.0f}% of the variation in demand. Rain changes the kind of trip more than the number: Flex Fare trips rise {r['flex_trips']['effect']:.0%}, while no clear rise is seen in other trips. Journeys take {r['journey_time']['effect']:.0%} longer in rain, hidden in the averages because trips are also shorter. Flex Fare also supplied {f['flex_growth_share']:.0%} of growth.</p>"
            + f"<p><b>What can the business learn?</b> Set supply by weekday and hour, protect the airports, plan Flex Fare separately, and measure travel time on the same journey. The first {min(5, len(ranked))} insights below matter most.</p>")


def write_report(cfg: Config) -> None:
    study = open_study(cfg)
    try:
        groups = sections(study)
        ranked, surprises, explorer = insights(study), unexpected(study), weather.explorer(study)
    finally:
        study.con.close()
    write_exports(study)
    write_markdown(study, ranked, surprises)
    issues = study.exports["data_quality_summary"].sort("rows", descending=True).filter(pl.col("rows") > 0).head(8).select("anomaly", "treatment", "rows", "percent_of_rows", "recommended_treatment")
    tests = study.facts["tests"].select("question", "effect", "statistic", "p_after_holm", "significant", "practical_meaning")
    names = list(groups)
    links = [("summary", "Summary"), ("insights", "Insights"), ("surprises", "Surprises"), ("explore", "Explore"), *[(f"s{i}", n) for i, n in enumerate(names)], ("limits", "Limits")]
    body = [f"<p>Yellow taxi trips and hourly weather, {study.facts['first']:%-d %B %Y} to {study.facts['last']:%-d %B %Y}. Every figure is calculated from the source files and the cleaned data when this page is built.</p>",
            "<nav>" + "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in links) + "</nav>", f"<script>{get_plotlyjs()}</script>",
            '<h2 id="summary">Executive summary</h2>', summary(study, ranked), table_html("Most important data quality issues", issues), table_html("Main statistical results", tests),
            '<h2 id="insights">Business insights, ranked</h2><p>Each is scored from 1 to 3 on business relevance, strength of evidence, operational impact and data reliability. The scores are a judgement; the figures are calculated.</p>', *[insight_html(n, i) for n, i in enumerate(ranked, 1)],
            '<h2 id="surprises">Unexpected discoveries</h2>', bullets(surprises, "ol"),
            '<h2 id="explore">Explore the data</h2><p>Filter every trip by borough, weather, day type, date and hour. These figures are unadjusted: they do not hold the time of day fixed.</p>', explorer]
    for i, (name, group) in enumerate(groups.items()):
        body.append(f'<h2 id="s{i}">{html.escape(name)}</h2>' + "\n".join(folded(a) for a in group))
        if name == "Forecasting":
            body.append(table_html("Suggested forecasting features", forecast_features(study)))
    body.append('<h2 id="limits">Limitations</h2>' + bullets(LIMITATIONS) + "<h3>Data that would improve the analysis</h3>" + bullets(MORE_DATA))
    title = "NYC taxi and weather: advanced exploratory analysis"
    path = cfg.path("reports") / "Advanced_EDA_Report.html"
    path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>' + "\n".join(body) + "</body></html>")
    log.info("wrote %s with %d insights", path, len(ranked))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    write_report(load_config())
