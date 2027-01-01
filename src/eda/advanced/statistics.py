"""Formal tests of the questions in the brief, and relationships between the main variables."""
import math

import numpy as np
import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import BOROUGHS, Study, city_hours, clustered_ols, group_codes, holm, interactive, p_text, t_critical, t_p_value
from src.eda.common import Analysis


def welch(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch's t-test of mean(b) - mean(a), with Hedges' g."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    difference, error = b.mean() - a.mean(), math.sqrt(va + vb)
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    reach = t_critical(int(df)) * error
    return {"effect": difference, "low": difference - reach, "high": difference + reach, "t": difference / error, "df": int(df), "p": t_p_value(difference / error, int(df)), "g": difference / pooled * (1 - 3 / (4 * (len(a) + len(b)) - 9))}


def friedman(values: np.ndarray) -> tuple[float, float, float]:
    """Friedman's test for four related groups (rows are days): chi-square, p-value and Kendall's W."""
    n, k = values.shape
    if k != 4:
        raise ValueError("the closed-form p-value used here holds for 3 degrees of freedom")
    ranks = values.argsort(axis=1).argsort(axis=1) + 1
    chi2 = 12 / (n * k * (k + 1)) * (ranks.sum(0) ** 2).sum() - 3 * n * (k + 1)
    return chi2, math.erfc(math.sqrt(chi2 / 2)) + math.sqrt(2 * chi2 / math.pi) * math.exp(-chi2 / 2), chi2 / (n * (k - 1))


def tests(study: Study) -> Analysis:
    hours = city_hours(study).filter(~pl.col("is_holiday"))
    dates = hours["full_date"].rank("dense").to_numpy()
    calendar = group_codes(hours, "month", "day_of_week", "hour_key")
    wet = np.column_stack([hours["wet"].to_numpy() == "Rain", hours["wet"].to_numpy() == "Snow"]).astype(float)

    def weather_test(column, which):
        y = hours[column].cast(pl.Float64).to_numpy()
        use = ~np.isnan(np.where(y == None, np.nan, y).astype(float))  # noqa: E711
        return clustered_ols(np.log(y[use].astype(float)), wet[use], calendar[use], dates[use])[which]
    duration, journey, demand, fare = weather_test("avg_duration", 0), weather_test("journey_time", 0), weather_test("trips", 0), weather_test("avg_fare", 1)
    daily = study.facts["daily"].filter(~pl.col("is_holiday"))
    weekday, weekend = (daily.filter((pl.col("day_of_week") >= 6) == flag)["trips"].cast(pl.Float64).to_numpy() for flag in (False, True))
    days = welch(weekday, weekend)
    rng, pool = np.random.default_rng(7), np.concatenate([weekday, weekend])
    shuffled = [abs(p[:len(weekend)].mean() - p[len(weekend):].mean()) for p in (rng.permutation(pool) for _ in range(5000))]
    permutation = (sum(s >= abs(days["effect"]) for s in shuffled) + 1) / 5001
    boroughs = study.q("select full_date, pickup_borough as borough, avg(net_revenue) as revenue_per_trip from trips_enriched where pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') group by all").pivot(on="borough", index="full_date", values="revenue_per_trip").sort("full_date")
    chi2, p_borough, w = friedman(boroughs.select(BOROUGHS).to_numpy())
    percent = lambda r: (100 * (math.exp(r["effect"]) - 1), 100 * (math.exp(r["low"]) - 1), 100 * (math.exp(r["high"]) - 1))  # noqa: E731
    typical = {c: hours[c].cast(pl.Float64).mean() for c in ("avg_duration", "avg_fare", "trips")}
    def row(question, null, alternative, test, statistic, p, effect, low, high, size, practical):
        return {"question": question, "null_hypothesis": null, "alternative": alternative, "test": test, "statistic": statistic, "p_value": p, "effect": effect, "low": low, "high": high, "effect_size": size, "practical_meaning": practical}
    regression = "Regression of the logarithm on rain and snow, month-weekday-hour fixed, errors clustered by date"
    rows = []
    for question, what, r, minutes in [("1a. Is average duration different in rain?", "Mean duration", duration, typical["avg_duration"]), ("1b. Does the same journey take longer in rain?", "Mean time for the same journey", journey, typical["avg_duration"]),
                                       ("2. Is hourly demand different in comparable rainy hours?", "Mean trips", demand, typical["trips"]), ("3. Is average fare different in snow?", "Mean fare", fare, typical["avg_fare"])]:
        e, lo, hi = percent(r)
        unit = {"1": f"{minutes * e / 100:+.1f} minutes on a {minutes:.0f}-minute trip", "2": f"{minutes * e / 100:+,.0f} trips in an average hour", "3": f"${minutes * e / 100:+.2f} on a ${minutes:.2f} fare".replace("$-", "-$").replace("$+", "+$")}[question[0]]
        group = "snowy" if question[0] == "3" else "rainy"
        rows.append(row(question, f"{what} is the same in {group} and dry hours", "It differs", regression, f"t({r['df']}) = {r['t']:.2f}", r["p"], f"{e:+.1f}%", f"{lo:+.1f}%", f"{hi:+.1f}%", f"{e:+.1f}% of the mean", unit))
    rows.append(row("4. Does daily demand differ between weekdays and weekends?", "Mean daily trips are equal", "They differ", "Welch's t-test on daily totals", f"t({days['df']}) = {days['t']:.2f}", days["p"], f"{days['effect']:+,.0f} trips", f"{days['low']:+,.0f}", f"{days['high']:+,.0f}", f"Hedges' g = {days['g']:.2f}",
                    f"Weekend days carry {days['effect'] / weekday.mean():+.1%}. Shuffling the days gives p = {permutation:.3f}"))
    rows.append(row("5. Does revenue per trip differ between boroughs?", "All four boroughs have the same distribution each day", "At least one differs", "Friedman test on daily means, blocked by date", f"chi-square(3) = {chi2:.0f}", p_borough, f"${boroughs['Queens'].mean():.2f} Queens, ${boroughs['Manhattan'].mean():.2f} Manhattan", "-", "-", f"Kendall's W = {w:.2f}", "Queens is highest because of airport trips"))
    adjusted = holm([r["p_value"] for r in rows])
    table = pl.DataFrame([r | {"p_value": p_text(r["p_value"]), "p_after_holm": p_text(a), "significant": a < 0.05} for r, a in zip(rows, adjusted)])

    def lag_one(values):
        return float(np.corrcoef(values[1:], values[:-1])[0, 1])
    skew = lambda v: float((((v - v.mean()) / v.std()) ** 3).mean())  # noqa: E731
    off = study.facts["daily"].drop_nulls("unexplained_percent")["unexplained_percent"].to_numpy()
    checks = pl.DataFrame([("Tests 1 to 3: independence", "Hours of one day move together", "Errors clustered by date; 88 dates"), ("Tests 1 to 3: skew", f"Hourly trips have skewness {skew(hours['trips'].to_numpy().astype(float)):.2f}", "Logarithms used so that effects read as percentages"),
                           ("Test 4: equal spread", f"Standard deviation {weekday.std(ddof=1):,.0f} on weekdays, {weekend.std(ddof=1):,.0f} at weekends", "Welch's version does not need equal spread"),
                           ("Test 4: independence", f"After removing trend and weekday, one day correlates with the next at {lag_one(off):.2f}", "Raw totals also trend upwards, so read this p-value as approximate"),
                           ("Test 5: shape", "Revenue per trip is skewed", "Rank test within each day; no shape assumed"), ("All: several tests", f"{len(rows)} tests", "Holm's correction applied")], schema=["assumption", "what_the_data_shows", "how_it_is_handled"], orient="row")
    study.facts |= {"tests": table, "test_journey": percent(journey), "test_days": days, "test_duration": percent(duration), "holm": dict(zip([r["question"].split(".")[0] for r in rows], adjusted))}
    significant = table.filter(pl.col("significant"))["question"].to_list()
    return Analysis("Hypothesis tests", "Which differences are larger than chance would explain?", "Six tests, each with a stated null hypothesis, an interval and an effect size. A small p-value means the difference is unlikely to be chance, not that it matters.",
                    [f"{r['question']} {r['effect']} ({r['statistic']}, {r['p_value']}; {r['p_after_holm']} after correction). {r['practical_meaning']}." for r in table.iter_rows(named=True)] + [f"{len(significant)} of {table.height} remain significant after correction."],
                    "Borough and same-journey differences are both reliable and useful. The rain effect on demand is reliable as an association, but the lag test shows part of it belongs to the day itself.",
                    "Regression intervals here can differ slightly from the resampled ones in the weather section; both hold the calendar fixed.", tables=[("Tests", table), ("Assumptions", checks)])


def relationships(study: Study) -> Analysis:
    hours = city_hours(study).filter(~pl.col("is_holiday"))
    keys = ["month", "day_of_week", "hour_key"]
    columns = {"temperature_c": "Temperature", "precipitation_mm": "Precipitation", "snowfall_cm": "Snowfall", "trips": "Trips", "flex_trips": "Flex Fare trips", "revenue": "Revenue", "avg_fare": "Average fare", "avg_distance": "Average distance", "avg_duration": "Average duration", "journey_time": "Same-journey time"}
    numbers = hours.select(pl.col(list(columns)).cast(pl.Float64), *keys)
    adjusted = numbers.with_columns(pl.col(list(columns)) - pl.col(list(columns)).mean().over(keys))
    matrix = lambda frame: [[frame.drop_nulls().select(pl.corr(a, b, method="spearman")).item() for b in columns] for a in columns]  # noqa: E731
    raw, clean = matrix(numbers), matrix(adjusted)
    names = list(columns.values())
    figure = go.Figure(go.Heatmap(z=clean, x=names, y=names, zmin=-1, zmax=1, colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]], text=[[f"{v:.2f}" for v in r] for r in clean], texttemplate="%{text}", xgap=2, ygap=2, hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>"))
    figure.update_layout(updatemenus=[{"type": "buttons", "direction": "right", "x": 0, "y": 1.02, "xanchor": "left", "yanchor": "bottom", "buttons": [
        {"label": label, "method": "restyle", "args": [{"z": [z], "text": [[[f"{v:.2f}" for v in r] for r in z]]}]} for label, z in (("Calendar removed", clean), ("Raw", raw))]}])
    figure.update_yaxes(autorange="reversed")
    study.con.execute("""create or replace temp table pairs as select valid_distance::double as distance, valid_duration::double as duration, valid_fare::double as fare, rate_code_id = 1 as standard from trips_enriched
        where valid_distance is not null and valid_duration is not null and valid_fare is not null and hash(trip_key) % 40 = 0 order by trip_key""")
    sample = study.q("select * from pairs")
    trips = pl.DataFrame([{"pair": f"{a} and {b}", "pearson": sample.select(pl.corr(a, b)).item(), "spearman": sample.select(pl.corr(a, b, method="spearman")).item(), "spearman_standard_rate": sample.filter(pl.col("standard")).select(pl.corr(a, b, method="spearman")).item()} for a, b in [("distance", "fare"), ("duration", "fare"), ("distance", "duration")]])
    i, j = names.index("Temperature"), names.index("Trips")
    f, r = names.index("Flex Fare trips"), names.index("Precipitation")
    return Analysis("Relationships between variables", "Which measures move together, before and after removing the calendar?", "Spearman correlations between hourly measures, raw and as differences from the mean of the same month, weekday and hour. Trip-level pairs use a fixed 1 in 40 sample.",
                    [f"Temperature and trips: {raw[i][j]:.2f} raw, {clean[i][j]:.2f} with the calendar removed.", f"Precipitation and Flex Fare trips: {raw[r][f]:.2f} raw, {clean[r][f]:.2f} with the calendar removed. Precipitation and all trips: {clean[r][j]:.2f}.", f"Distance and fare correlate at {trips['spearman'][0]:.2f}, duration and fare at {trips['spearman'][1]:.2f}."],
                    "The calendar creates most raw correlations. The ones that survive are the ones worth modelling.", "Correlation measures steady movement in one direction; it misses effects that appear only in heavy rain.", tables=[("Trip-level pairs", trips)], embeds=[interactive(figure, "correlation", "", 520)])


def analyse(study: Study) -> list[Analysis]:
    return [tests(study), relationships(study)]
