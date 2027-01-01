"""Shared state, hourly tables and small statistics for the advanced EDA. NumPy only: SciPy is not a project dependency."""
import math
from dataclasses import dataclass, field

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl

from src.eda.common import INK, MUTED, open_warehouse
from src.utils.config import Config
from src.utils.db import query

BOROUGHS = ["Manhattan", "Queens", "Brooklyn", "Bronx"]  # the others have too few pickups to compare
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
FLEX, CARD = "Flex Fare", "Credit card"
# TLC's code for "unknown rate". One vendor uses it on card trips with every tip recorded as $0.
UNTIPPED_RATE_CODE = 99
WET = {"Rainy": "Rain", "Heavy rain": "Rain", "Snowy": "Snow", "Clear": "Clear", "Unknown": "Unknown"}


@dataclass
class Study:
    """One run of the analysis. `facts` carries numbers to the insights; `exports` becomes the CSV files."""
    cfg: Config
    con: duckdb.DuckDBPyConnection
    facts: dict = field(default_factory=dict)
    exports: dict[str, pl.DataFrame] = field(default_factory=dict)

    def q(self, sql: str) -> pl.DataFrame:
        return query(self.con, sql)

    def one(self, sql: str) -> dict:
        return self.q(sql).row(0, named=True)


def open_study(cfg: Config) -> Study:
    """The warehouse, read-only, plus temporary tables. Nothing here changes a source file or the gold database."""
    con = open_warehouse(cfg)
    con.execute("""create temp table payment_hours as select weather_key, count(*) filter (payment_type = 'Flex Fare') as flex_trips,
        count(*) filter (payment_type is distinct from 'Flex Fare') as street_trips from trips_enriched group by 1""")
    # Tips are only recorded for cards, and never under rate code 99, so tip figures use these trips alone.
    con.execute(f"""create temp view tipped_trips as select *, tip_amount / (total_amount - tip_amount) as tip_rate from trips_enriched
        where payment_type = '{CARD}' and rate_code_id is distinct from {UNTIPPED_RATE_CODE} and valid_fare > 0 and total_amount > tip_amount""")
    # Typical duration of the same journey (zone pair, weekday or weekend, hour, month). At least 20 trips each.
    con.execute("""create temp view comparable_trips as select * from trips_enriched where valid_duration >= 1 and valid_distance is not null
        and not is_holiday and pickup_zone_id < 264 and dropoff_zone_id < 264""")
    con.execute("""create temp table journeys as select pickup_zone_id, dropoff_zone_id, is_weekend, hour_key, month,
        avg(valid_duration) as typical_duration, count(*) as trips from comparable_trips group by all having count(*) >= 20""")
    con.execute("""create temp table journey_hours as select weather_key, sum(valid_duration)::double / sum(typical_duration)::double as journey_time,
        count(*) as journey_trips from comparable_trips join journeys using (pickup_zone_id, dropoff_zone_id, is_weekend, hour_key, month) group by 1""")
    return Study(cfg, con)


def city_hours(study: Study) -> pl.DataFrame:
    """One row per real hour, in time order, with the Flex Fare split and the same-journey duration index."""
    hours = study.q("""select c.*, flex_trips, street_trips, journey_time from city_hours c join payment_hours using (weather_key)
        left join journey_hours using (weather_key) order by weather_key""")
    return hours.with_columns(
        wet=pl.col("weather_category").replace_strict(WET), revenue_per_trip=pl.col("revenue") / pl.col("trips"),
        avg_speed=60 * pl.col("avg_distance") / pl.col("avg_duration"), is_weekend=pl.col("day_of_week") >= 6,
        is_peak=(pl.col("day_of_week") <= 5) & pl.col("hour_key").is_in(study.cfg["peak_hours"]))


# --- statistics -----------------------------------------------------------------------------------------------------

def t_p_value(t: float, df: int) -> float:
    """Two-sided p-value of Student's t, by numerical integration over the angle (t = sqrt(df) tan a)."""
    angle = np.linspace(math.atan(abs(t) / math.sqrt(df)), math.pi / 2, 20_001)
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    return min(1.0, 2 * scale * float(np.trapezoid(np.cos(angle) ** (df - 1), angle)))


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def group_codes(frame: pl.DataFrame, *columns: str) -> np.ndarray:
    """A number from 0 for each combination of values."""
    return frame.select(pl.struct(columns).rank("dense")).to_series().to_numpy().astype(int) - 1


def dummies(frame: pl.DataFrame, *columns: str) -> np.ndarray:
    """One 0/1 column per combination of values."""
    codes = group_codes(frame, *columns)
    return np.eye(codes.max() + 1)[codes]


def absorb(controls: np.ndarray, *values: np.ndarray) -> list[np.ndarray]:
    """What is left of each array after a least-squares fit on the controls: a matrix, or group codes for one set of groups."""
    if controls.ndim == 1:  # one set of groups: the fit is the group mean
        size = np.maximum(np.bincount(controls), 1)
        columns = [v.reshape(len(v), -1) for v in values]
        return [(c - np.column_stack([np.bincount(controls, c[:, j]) / size for j in range(c.shape[1])])[controls]).reshape(v.shape) for v, c in zip(values, columns)]
    u, s, _ = np.linalg.svd(controls, full_matrices=False)
    u = u[:, s > s.max() * 1e-10]
    return [v - u @ (u.T @ v) for v in values]


def clustered_ols(y: np.ndarray, x: np.ndarray, controls: np.ndarray, clusters: np.ndarray) -> list[dict]:
    """Coefficients of x with standard errors clustered (by date): hours in a day are not independent."""
    y, x = absorb(controls, y, x)
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    names = np.unique(clusters)
    scores = np.array([x[clusters == c].T @ residual[clusters == c] for c in names])
    df = len(names) - 1
    errors = np.sqrt(np.diag(bread @ scores.T @ scores @ bread) * (df + 1) / df)
    reach = t_critical(df)
    return [{"effect": float(b), "low": float(b - reach * e), "high": float(b + reach * e), "t": float(b / e), "df": df,
             "p": t_p_value(b / e, df)} for b, e in zip(beta, errors)]


def t_critical(df: int, alpha: float = 0.05) -> float:
    low, high = 1.0, 20.0
    while high - low > 1e-6:
        middle = (low + high) / 2
        low, high = (middle, high) if t_p_value(middle, df) > alpha else (low, middle)
    return high


def holm(p_values: list[float]) -> list[float]:
    """Holm's correction for testing several hypotheses at once."""
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, p_values[index] * (len(p_values) - rank)))
        adjusted[index] = running
    return adjusted


def robust_z(values: np.ndarray) -> np.ndarray:
    """Distance from the median in units of 1.4826 x MAD, so outliers do not hide themselves."""
    centre = np.nanmedian(values)
    return (values - centre) / (1.4826 * np.nanmedian(np.abs(values - centre)))


def change_point(values: np.ndarray, block: int = 7, draws: int = 2000, seed: int = 7) -> tuple[int, float]:
    """Index where a single shift in level fits best (largest CUSUM), and its p-value.

    The p-value shuffles whole weeks, because neighbouring days resemble each other. A steady trend also gives a
    small p-value: the test says the level moved, not that it moved overnight.
    """
    def cusum(v):
        n, k = len(v), np.arange(1, len(v))
        return np.abs(np.cumsum(v - v.mean())[:-1]) / np.sqrt(k * (n - k) / n)
    observed = cusum(values)
    blocks = [values[i:i + block] for i in range(0, len(values), block)]
    rng = np.random.default_rng(seed)
    beaten = sum(cusum(np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])).max() >= observed.max() for _ in range(draws))
    return int(observed.argmax()) + 1, (beaten + 1) / (draws + 1)


def k_means(points: np.ndarray, k: int, starts: int = 30, seed: int = 7) -> np.ndarray:
    """Labels from the best of several seeded starts, so the result never varies."""
    rng, best = np.random.default_rng(seed), (np.inf, None)
    for _ in range(starts):
        centres = points[rng.choice(len(points), k, replace=False)]
        for _ in range(100):
            distance = ((points[:, None] - centres) ** 2).sum(2)
            labels = distance.argmin(1)
            updated = np.array([points[labels == i].mean(0) if (labels == i).any() else centres[i] for i in range(k)])
            if np.allclose(updated, centres):
                break
            centres = updated
        best = min(best, (distance.min(1).sum(), labels), key=lambda b: b[0])
    return best[1]


# --- interactive charts ---------------------------------------------------------------------------------------------

def interactive(figure: go.Figure, name: str, title: str, height: int = 420, **layout) -> str:
    """A Plotly chart as HTML. The page or notebook supplies plotly.js once."""
    figure.update_layout(title={"text": title, "font": {"size": 15}, "x": 0, "xref": "paper"}, height=height, template="plotly_white", colorway=SERIES,
                         font={"family": "system-ui, sans-serif", "color": INK, "size": 12}, margin={"l": 60, "r": 20, "t": 64, "b": 50},
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right"}, **layout)
    figure.update_xaxes(gridcolor="#e7e7e7", title_font_color=MUTED)
    figure.update_yaxes(gridcolor="#e7e7e7", title_font_color=MUTED)
    return figure.to_html(full_html=False, include_plotlyjs=False, div_id=f"adv-{name}", config={"displaylogo": False, "responsive": True})
