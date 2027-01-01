"""Findings turned into decisions. A finding is reported only while the data still supports it (`holds`)."""
from dataclasses import dataclass

import polars as pl

from src.eda.advanced.base import Study, p_text
from src.eda.temporal_analysis import hour_label
from src.eda.weather_analysis import interval


@dataclass
class Insight:
    title: str
    observation: str
    evidence: str
    interpretation: str
    implication: str
    recommendation: str
    scores: tuple[int, int, int, int]  # business relevance, strength of evidence, operational impact, data reliability; 1 to 3, judged by the author
    holds: bool

    @property
    def total(self) -> int:
        return sum(self.scores)


def insights(study: Study) -> list[Insight]:
    f = study.facts
    rain, snow, by, pay = f["rain"], f["snow"], f["boroughs"], f["payment"]
    peak, low, best, worst = f["peak_hour"], f["low_hour"], f["minute_best"], f["minute_worst"]
    air, week, kinds = f["segments"].row(0, named=True), f["week"], f["naive_kinds"]
    same_day_flex = f["same_day"]["flex_trips"][0]
    points = [
        Insight("The clock and the calendar decide demand; weather barely adds to them", "Demand follows a weekly pattern that repeats closely.",
                f"Weekday and hour explain {f['explained']['variation_explained'][1]:.0f}% of the variation in hourly trips. Once the month is added too, weather explains {f['weather_of_rest']:.1%} of what is left. {hour_label(peak['hour_key'])} carries {peak['trips_per_hour'] / low['trips_per_hour']:.0f} times the trips of {hour_label(low['hour_key'])}.",
                "Most of what looks like a weather effect is the time of day.", "A roster built on weekday and hour is right most of the time.", "Set supply by weekday and hour first; treat weather as a small correction.", (3, 3, 3, 3), f["weather_of_rest"] < 0.1),
        Insight("Extra trips in rain are Flex Fare trips", "Demand is higher in rain, but almost only for app-booked trips.",
                f"In rain, Flex Fare trips are {interval(rain['flex_trips'])}; every other trip is {interval(rain['street_trips'])}. The Flex Fare link also holds between wet and dry hours of the same day ({p_text(same_day_flex['p'])}).",
                "People turn to the app when it rains, or ordinary taxis are already full. The data cannot say which.", "A wet-weather plan for street hails would aim at the wrong product.", "Before forecast rain, prepare Flex Fare capacity first, and measure refused or unanswered requests.", (3, 3, 3, 2),
                rain["flex_trips"]["clear_of_zero"] and not rain["street_trips"]["clear_of_zero"]),
        Insight("Rain slows the same journey, and the average duration hides it", "The same trip takes longer in rain, but people take shorter trips.",
                f"Time for the same journey is {interval(rain['journey_time'])}. Average distance is {interval(rain['avg_distance'])}. Average duration is {interval(rain['avg_duration'])}.",
                "Two real changes cancel in the average.", "A dashboard of average duration would show no problem on wet days.", "Track time for the same journey, not average duration, and add a few percent to arrival estimates in rain.", (3, 3, 2, 3), rain["journey_time"]["clear_of_zero"] and not rain["avg_duration"]["clear_of_zero"]),
        Insight("Airports earn far more than their share of trips", "A small number of airport trips brings a large part of revenue.", f"Trips to or from an airport are {air['percent_of_trips']:.0f}% of trips and {air['percent_of_revenue']:.0f}% of revenue, at ${air['revenue_per_trip']:.2f} each.",
                "Long distances and flat fares lift the value of each trip.", "Losing one airport trip costs as much as losing several city ones.", "Protect airport supply before city supply when both are short.", (3, 3, 3, 3), air["percent_of_revenue"] > 2 * air["percent_of_trips"]),
        Insight("Airports send out thousands more taxi trips than they receive", "Far more yellow taxi trips start at JFK and LaGuardia than end there.",
                f"JFK has {f['jfk']['pickups'] / f['jfk']['dropoffs']:.1f} departures per arrival and LaGuardia {f['lga']['pickups'] / f['lga']['dropoffs']:.1f}: about {f['airport_gap_per_day']:,.0f} more departures a day. The gap is widest at {f['airport_worst']['zone'].removesuffix(' Airport')} at {hour_label(f['airport_worst']['hour_key'])}.",
                "Taxis must drive there without a passenger, or wait there. Vehicle supply is not in the data, so a shortage is not proven.", "Empty mileage to the airports is a standing cost.", "Try pairing airport drop-offs with pickups, and offer a reason to accept evening trips to JFK.", (3, 3, 3, 3), f["airport_gap_per_day"] > 0),
        Insight("About half of the growth is Flex Fare", "Trips grew through the quarter, and one booking type grew much faster than the rest.",
                f"Trips per day rose {f['growth']:.0%} from the first month to the last. Flex Fare supplied {f['flex_growth_share']:.0%} of the rise; other trips grew {f['street_growth']:.0%}. The Flex Fare share stepped from {f['flex_change']['level_before']:.0%} to {f['flex_change']['level_after']:.0%} around {f['flex_change']['best_split']:%-d %B}.",
                "Two different trends are mixed in the total.", "A single growth rate would overstate street demand.", "Forecast the two kinds of trip separately, and ask what changed in late February.", (3, 3, 3, 2), 0.4 < f["flex_growth_share"] < 0.6),
        Insight("Busy hours are the worst paid per minute", "A minute with a passenger earns most when the city is quiet.", f"${best['fare_per_minute']:.2f} at {hour_label(best['hour_key'])} against ${worst['fare_per_minute']:.2f} at {hour_label(worst['hour_key'])}. Demand and fare per minute correlate at {f['minute_demand_correlation']:.2f} across the hours.",
                "Traffic lowers what each minute earns.", "Drivers may prefer to avoid the hours when passengers need them most.", "Check whether the rush-hour surcharge makes up for time lost in traffic.", (3, 3, 2, 2), f["minute_demand_correlation"] < -0.5),
        Insight("The JFK flat fare pays the same for very different work", "The price is fixed; the time is not.", f"The median flat-fare trip takes {f['jfk_fast']['median_minutes']:.0f} minutes at {hour_label(f['jfk_fast']['hour_key'])} and {f['jfk_slow']['median_minutes']:.0f} at {hour_label(f['jfk_slow']['hour_key'])}.",
                "The afternoon trip earns about half as much per minute.", "Afternoon JFK trips are the least attractive use of a driver's time.", "Review a time-of-day supplement on the flat fare.", (2, 3, 2, 3), f["jfk_slow"]["median_minutes"] > 1.5 * f["jfk_fast"]["median_minutes"]),
        Insight(f"{f['zones_for_80']} zones cover four trips in five", "Demand is concentrated in a small area.", f"The ten busiest zones hold {f['top10']:.0%} of pickups, and {f['zones_for_80']} of 263 zones hold 80%.", "Yellow taxis serve central Manhattan and the airports.", "Good placement in a few zones covers most of the business.", f"Focus placement and monitoring on these {f['zones_for_80']} zones.", (3, 3, 2, 3), f["zones_for_80"] < 60),
        Insight("Thursday, not Friday, is the peak", "The working week is busiest on Thursday.", f"Thursday carries {week['Thu']['trips_per_day']:,.0f} trips a day and Friday {week['Fri']['trips_per_day']:,.0f}. Thursday evenings run {week['Thu']['evening_trips_per_hour'] / week['Fri']['evening_trips_per_hour'] - 1:+.0%} against Friday.",
                "The pattern would fit fewer people in offices on Fridays; the data cannot confirm why.", "A roster built around Friday is a day late.", "Move peak cover to Thursday evening.", (3, 2, 2, 3), week["Thu"]["trips_per_day"] == max(d["trips_per_day"] for d in week.values())),
        Insight("Journeys took longer once the New Year lull ended", "The same journey was quickest in early January and slower for the rest of the quarter.", f"Time for the same journey is {f['journey_change']['change_percent']:+.0f}% after {f['journey_change']['best_split']:%-d %B} (p = {f['journey_change']['p_value']:.3f}). On weekdays {hour_label(f['slower_worst']['hour_key'])} worsened most, by {f['slower_worst']['longer_percent']:.0f}%.",
                "Most of the change is the quiet start of January; the last month is only somewhat slower than the rest.", "Plans based on early January would be too optimistic.", "Refresh travel-time assumptions monthly.", (2, 2, 2, 2), f["journey_change"]["change_percent"] > 0 and f["journey_change"]["p_value"] < 0.05),
        Insight("Late evening is the hardest time to predict", "Demand varies most around its normal level late at night.", f"{hour_label(f['wild']['hour_key'])} varies by {f['wild']['variation_percent']:.0f}% around normal, {hour_label(f['calm']['hour_key'])} by {f['calm']['variation_percent']:.0f}%. {f['spike_night']} of {f['spikes'].height} sudden zone spikes fell between 22:00 and 02:00.",
                "Events, delayed flights and nightlife do not follow the calendar.", "A fixed late roster will often be wrong.", "Keep a flexible late-evening reserve and link it to event and flight data.", (2, 2, 3, 3), f["wild"]["variation_percent"] > 1.5 * f["calm"]["variation_percent"]),
        Insight("A big snowstorm costs a day, not a week", "Trips fell sharply in the largest storm and returned at once.", f"{f['big_storm']['storm']} ({f['big_storm']['snow_cm']:.0f} cm): {f['big_storm']['against_usual_percent']:+.0f}% trips. The next day: {f['big_next']['against_usual_percent']:+.0f}%.", "Lost trips are not recovered later; demand simply returns to normal.", "Supply must be back within a day.", "Plan the restart for the morning after a storm.", (2, 1, 2, 3), f["big_storm"]["against_usual_percent"] < -15),
        Insight("Tips follow the payment screen, not the ride", "Many passengers tip exactly 20%, however slow the journey.", f"{f['tips']['exactly_20']:.0%} of card trips tip 20.0% of the bill. The slowest fifth of journeys gets {f['tip_slow']['avg_rate_percent'][4]:.1f}% on average, the fastest {f['tip_slow']['avg_rate_percent'][0]:.1f}%.",
                "Suggested buttons probably set the amount.", "Tip size is not a useful measure of service quality.", "If tip income matters, test the suggested amounts.", (2, 3, 1, 2), f["tips"]["exactly_20"] > 0.3),
        Insight("Brooklyn and the Bronx receive taxis but rarely fill them again", "Drop-offs far exceed pickups there.", f"Brooklyn has {by['Brooklyn']['pickups_per_dropoff']:.2f} pickups per drop-off and the Bronx {by['Bronx']['pickups_per_dropoff']:.2f}. Flex Fare is already {f['flex_brooklyn']:.0f}% of Brooklyn pickups against {f['flex_manhattan']:.0f}% in Manhattan.",
                "Most taxis return empty, as far as these records show.", "Unused capacity already sits in these boroughs.", "Use Flex Fare to offer return trips from Brooklyn.", (3, 3, 2, 2), by["Brooklyn"]["pickups_per_dropoff"] < 0.6),
        Insight("Disputed trips are where revenue is lost", "Most refunded money comes from trips marked as disputes.", f"{f['refunds']['payment_type'][0]} trips had ${f['refunds']['refunded_dollars'][0] / 1e6:.2f}M refunded, {f['refunds']['refunded_dollars'][0] / f['refunds']['refunded_dollars'].sum():.0%} of all matched refunds. {f['refunds']['refunded_percent'][0]:.0f}% of them were reversed.",
                "Vendor 1 reports no refunds, so the true figure may be higher.", "This is money already charged and then returned.", "Sample disputed trips to find the common reasons, and ask vendor 1 how it records refunds.", (2, 2, 2, 2), f["refunds"]["payment_type"][0] == "Dispute"),
        Insight("A simple forecast is good on normal days and poor on holidays", "Copying last week works until the calendar changes.", f"The average error is {kinds['Clear']:.0f}% in clear hours, {kinds['Snow']:.0f}% in snow and {kinds['Holiday']:.0f}% on holidays.", "The hard cases are few and known in advance.", "A model is worth building for exceptions, not for ordinary days.", "Judge any model on holidays and storms, not only on the overall error.", (2, 2, 2, 3), kinds["Holiday"] > 1.5 * kinds["Clear"]),
        Insight("Flex Fare costs more than the meter on the same route", "Agreed prices are higher than metered fares for similar trips.", f"${f['flex_price']['flex']:.2f} against ${f['flex_price']['card']:.2f} on the same routes and hours ({f['flex_price']['flex'] / f['flex_price']['card'] - 1:+.0%}); distance differs by {f['flex_price']['miles']:+.0%}.",
                "Part of the gap may be how fees are itemised.", "Growth in Flex Fare may lift average fares.", "Compare total prices, fees included, before drawing conclusions on pricing.", (2, 2, 2, 1), f["flex_price"]["flex"] > 1.03 * f["flex_price"]["card"])]
    return sorted((p for p in points if p.holds), key=lambda p: -p.total)


def unexpected(study: Study) -> list[str]:
    f = study.facts
    x = {r["borough"]: r for r in f["tip_boroughs"].iter_rows(named=True)}
    items = [
        (f["lag_after"]["p_value"] < 0.05, f"Rain that has not fallen yet 'predicts' demand: rain three hours later goes with {f['lag_after']['difference_percent']:+.1f}% trips, much like rain now ({f['lag_now']['difference_percent']:+.1f}%). Part of the rain effect belongs to the day, not the rain."),
        (True, f"{f['rollover']['trips']:,} trips last 20 to 24 hours yet cover a median of {f['rollover']['miles']:.1f} miles. {f['rollover']['vendor_2']:,} come from vendor 2: a date error, not marathon rides."),
        (True, f"{f['code99']['trips']:,} trips on rate code 99, nearly all paid by card, show no tip. Leaving them out cuts the Bronx's untipped share from {x['Bronx']['untipped_percent_all']:.0f}% to {x['Bronx']['untipped_percent_without_99']:.0f}% and Brooklyn's from {x['Brooklyn']['untipped_percent_all']:.0f}% to {x['Brooklyn']['untipped_percent_without_99']:.0f}%."),
        (not f["rain"]["street_trips"]["clear_of_zero"], f"Without Flex Fare, no clear rise in demand during rain can be shown ({f['rain']['street_trips']['effect']:+.0%}, interval includes zero)."),
        (f["holm"]["4"] > 0.05, f"Weekday and weekend totals are not clearly different ({f['test_days']['effect']:+,.0f} trips a day at weekends, p = {f['test_days']['p']:.2f}); only the shape of the day changes."),
        (f["big_storm"]["journey_time_percent"] < 0, f"In the largest snowstorm, taxis that ran were faster: the same journey took {-f['big_storm']['journey_time_percent']:.0f}% less time."),
        (True, f"Vendor 1 reports no refunds in three months, while {f['vendors']['negative_total_percent'][1]:.1f}% of vendor 2's rows are refunds."),
        (True, f"Temperature and demand correlate at {f['temperature_raw']:.2f}, but the link vanishes once the calendar is held fixed ({100 * f['temperature']['effect']:+.1f}% per 10 °C, interval includes zero)."),
        (True, f"{f['short_expensive']['trips']:,} trips cost over $50 for under a mile. The rate code explains {f['short_expensive']['negotiated_percent'] + f['short_expensive']['jfk_flat_percent']:.0f}% of them."),
        (True, f"{f['walkable']['share']:.0%} of trips are under one mile, and at {hour_label(f['crawl']['hour_key'])} {f['crawl']['under_4_mph_percent']:.0f}% of weekday Manhattan trips are no faster than walking."),
        (f["flex_street_link"] > 0, f"On days with more Flex Fare trips than usual there are not fewer ordinary trips (Spearman {f['flex_street_link']:+.2f}).")]
    return [text for holds, text in items if holds][:10]


def forecast_features(study: Study) -> pl.DataFrame:
    return pl.DataFrame([("Hour and weekday together", "Explains most demand", "In the calendar"), ("Same hour last week, and last week's daily level", f"Alone gives a {study.facts['naive']:.0f}% error", "In forecast_features_hourly"), ("Previous hour", "Useful for one hour ahead only", "In forecast_features_hourly"),
                         ("Holiday, and day before or after", f"{study.facts['naive_kinds']['Holiday']:.0f}% error without it", "Holiday flag exists; add neighbours"), ("Flex Fare share, or a separate Flex Fare target", "Different trend and rain response", "To add"), ("Rain amount, by kind of trip", "Matters for Flex Fare", "Use forecast weather when live"),
                         ("Snowfall over the day", "Rare but large", "To add"), ("Zone type", "Different daily shapes", "Zone types in this report"), ("Events and flight arrivals", "Late-evening spikes", "Not available")], schema=["feature", "why", "status"], orient="row")


LIMITATIONS = [
    "Three winter months. Growth cannot be separated from season, and hot weather is not covered.",
    "Completed yellow taxi trips only. Unmet demand, empty mileage, app-based services and green taxis are not recorded.",
    "One modelled weather point for the whole city, so borough differences in weather are invisible.",
    "Heavy rain fell on few days and only four days had 3 cm of snow or more. Those results rest on little evidence.",
    "All weather results are associations. The lag test shows that part of the rain link belongs to the day.",
    "Tips exclude cash, Flex Fare and rate code 99. Vendor 1 reports no refunds.",
    "Many comparisons were made. Correction for that was applied to the hypothesis tests only."]
MORE_DATA = ["At least a full year of trips", "Taxi shifts or positions, to measure supply", "App-based and green taxi trips, to see whether people switch", "Flight arrivals and an events calendar, to test the late-evening spikes", "Weather by borough, and the forecasts people saw", "TLC notes on rate code 99 and Flex Fare fees"]
