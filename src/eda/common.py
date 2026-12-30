"""Building blocks shared by the EDA report, the notebook and the data quality report."""
import base64
import html
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import matplotlib
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.config import Config  # noqa: E402
from src.utils.db import connect  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
plt.rcParams.update({
    "figure.figsize": (9, 3.8), "figure.dpi": 110, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlepad": 12, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "legend.frameon": False, "text.parse_math": False, "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA])})


@dataclass(repr=False)
class Analysis:
    """One business question, answered. Findings must be computed from the data, never typed in."""
    title: str
    question: str
    method: str
    findings: list[str]
    interpretation: str
    limitations: str = ""
    headline: str = ""  # shown in the executive summary
    tables: list[tuple[str, pl.DataFrame]] = field(default_factory=list)
    charts: list[tuple[Path, str]] = field(default_factory=list)  # (png, description)
    embeds: list[str] = field(default_factory=list)  # ready-made HTML, used for the interactive map

    def __repr__(self) -> str:  # notebooks save this too; the default would include local file paths
        return f"Analysis({self.title!r})"

    def _repr_html_(self) -> str:
        parts = [f"<h3>{html.escape(self.title)}</h3>",
                 f"<p><b>Business question.</b> {html.escape(self.question)}</p>",
                 f"<p><b>Analysis.</b> {html.escape(self.method)}</p>",
                 "<p><b>Findings</b></p><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in self.findings) + "</ul>"]
        for path, description in self.charts:
            data = base64.b64encode(path.read_bytes()).decode()
            parts.append(f'<img alt="{html.escape(description)}" src="data:image/png;base64,{data}" style="max-width:100%">')
        parts += self.embeds
        parts += [table_html(caption, frame) for caption, frame in self.tables]
        parts.append(f"<p><b>Interpretation.</b> {html.escape(self.interpretation)}</p>")
        if self.limitations:
            parts.append(f"<p><b>Limitations.</b> {html.escape(self.limitations)}</p>")
        return "\n".join(parts)


def _cell(value) -> str:
    if value is None:
        return '<td class="n">-</td>'
    if isinstance(value, bool):
        return f"<td>{'yes' if value else 'no'}</td>"
    if isinstance(value, float) and 0 < abs(value) < 0.005:
        return '<td class="n">&lt; 0.01</td>' if value > 0 else '<td class="n">&gt; -0.01</td>'
    if isinstance(value, float):
        return f'<td class="n">{value:,.0f}</td>' if abs(value) >= 1e5 else f'<td class="n">{value:,.2f}</td>'
    if isinstance(value, int):
        return f'<td class="n">{value:,}</td>'
    return f"<td>{html.escape(str(value))}</td>"


def table_html(caption: str, frame: pl.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in frame.columns)
    body = "".join("<tr>" + "".join(_cell(v) for v in row) + "</tr>" for row in frame.iter_rows())
    return (f'<div class="t"><table><caption>{html.escape(caption)}</caption><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


PAGE_STYLE = """
body{font:15px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:1000px;margin:0 auto;padding:24px}
h1{font-size:28px;margin-bottom:4px} h2{font-size:22px;margin-top:48px;border-bottom:1px solid #ddd;padding-bottom:6px}
h3{font-size:17px;margin-top:32px} .t{overflow-x:auto;margin:16px 0} table{border-collapse:collapse;font-size:13px}
caption{text-align:left;font-weight:600;padding:6px 0} th,td{padding:5px 10px;border-bottom:1px solid #e4e4e4;text-align:left}
th{color:#666;font-weight:600} .n{text-align:right;font-variant-numeric:tabular-nums} img{max-width:100%;margin:12px 0}
nav a{margin-right:14px;white-space:nowrap} a{color:#1b64be} .bad{color:#b3261e;font-weight:600}
"""


def page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{PAGE_STYLE}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>")


def save_chart(cfg: Config, figure, name: str, description: str) -> tuple[Path, str]:
    path = cfg.path("reports") / "charts" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path, description


def bars(ax, labels, values, title: str, fmt: str = "{:,.0f}", color=BLUE) -> None:
    """Horizontal bars, largest first as given, labelled at the end."""
    labels, values = list(labels)[::-1], list(values)[::-1]
    drawn = ax.barh(labels, values, color=color, height=0.65)
    ax.bar_label(drawn, labels=[fmt.format(v) for v in values], padding=4, fontsize=8, color=INK)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.16)


def change(value: float) -> str:
    """0.043 -> '4.3% higher'."""
    return f"{abs(value):.1%} {'higher' if value >= 0 else 'lower'}"


def open_warehouse(cfg: Config) -> duckdb.DuckDBPyConnection:
    """Read-only connection plus two hourly temp tables that most of the EDA uses."""
    if not cfg.path("warehouse").exists():
        raise FileNotFoundError("No gold database: run `make gold` first")
    con = connect(cfg.path("warehouse"), read_only=True)
    for table, borough in [("city_hours", ""), ("borough_hours", "pickup_borough,")]:
        con.execute(f"""create temp table {table} as
            select weather_key, {borough} any_value(hour_local) as hour_local, any_value(full_date) as full_date,
                   any_value(month) as month, any_value(day_of_week) as day_of_week, any_value(hour_key) as hour_key,
                   any_value(is_holiday) as is_holiday, any_value(temperature_c) as temperature_c,
                   any_value(precipitation_mm) as precipitation_mm, any_value(snowfall_cm) as snowfall_cm,
                   any_value(weather_category) as weather_category, count(*) as trips,
                   sum(net_revenue)::double as revenue, avg(valid_fare) as avg_fare,
                   avg(valid_duration) as avg_duration, avg(valid_distance) as avg_distance
            from trips_enriched group by weather_key{', pickup_borough' if borough else ''} order by all""")
    return con
