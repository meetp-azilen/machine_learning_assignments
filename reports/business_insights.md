# Business insights

NYC yellow taxi trips and weather, 1 January 2024 to 31 March 2024. Written by `python -m src.eda.advanced.report`; do not edit by hand.

Each finding is scored from 1 to 3 on business relevance, strength of evidence, operational impact and data reliability. The scores are the author's judgement.

## 1. The clock and the calendar decide demand; weather barely adds to them

- **Observation:** Demand follows a weekly pattern that repeats closely.
- **Evidence:** Weekday and hour explain 98% of the variation in hourly trips. Once the month is added too, weather explains 0.8% of what is left. 18:00 carries 12 times the trips of 04:00.
- **Interpretation:** Most of what looks like a weather effect is the time of day.
- **Business implication:** A roster built on weekday and hour is right most of the time.
- **Recommendation:** Set supply by weekday and hour first; treat weather as a small correction.
- **Score:** 12 of 12

## 2. Airports earn far more than their share of trips

- **Observation:** A small number of airport trips brings a large part of revenue.
- **Evidence:** Trips to or from an airport are 9% of trips and 26% of revenue, at $76.31 each.
- **Interpretation:** Long distances and flat fares lift the value of each trip.
- **Business implication:** Losing one airport trip costs as much as losing several city ones.
- **Recommendation:** Protect airport supply before city supply when both are short.
- **Score:** 12 of 12

## 3. Airports send out thousands more taxi trips than they receive

- **Observation:** Far more yellow taxi trips start at JFK and LaGuardia than end there.
- **Evidence:** JFK has 4.4 departures per arrival and LaGuardia 2.7: about 5,480 more departures a day. The gap is widest at JFK at 22:00.
- **Interpretation:** Taxis must drive there without a passenger, or wait there. Vehicle supply is not in the data, so a shortage is not proven.
- **Business implication:** Empty mileage to the airports is a standing cost.
- **Recommendation:** Try pairing airport drop-offs with pickups, and offer a reason to accept evening trips to JFK.
- **Score:** 12 of 12

## 4. Extra trips in rain are Flex Fare trips

- **Observation:** Demand is higher in rain, but almost only for app-booked trips.
- **Evidence:** In rain, Flex Fare trips are 68.7% higher (95% interval +35.0% to +107.8%); every other trip is 3.0% higher (95% interval -1.3% to +7.6%, which could be no difference). The Flex Fare link also holds between wet and dry hours of the same day (p < 0.001).
- **Interpretation:** People turn to the app when it rains, or ordinary taxis are already full. The data cannot say which.
- **Business implication:** A wet-weather plan for street hails would aim at the wrong product.
- **Recommendation:** Before forecast rain, prepare Flex Fare capacity first, and measure refused or unanswered requests.
- **Score:** 11 of 12

## 5. Rain slows the same journey, and the average duration hides it

- **Observation:** The same trip takes longer in rain, but people take shorter trips.
- **Evidence:** Time for the same journey is 4.3% higher (95% interval +2.0% to +6.4%). Average distance is 4.8% lower (95% interval -8.6% to -1.1%). Average duration is 1.3% higher (95% interval -0.9% to +3.9%, which could be no difference).
- **Interpretation:** Two real changes cancel in the average.
- **Business implication:** A dashboard of average duration would show no problem on wet days.
- **Recommendation:** Track time for the same journey, not average duration, and add a few percent to arrival estimates in rain.
- **Score:** 11 of 12

## 6. About half of the growth is Flex Fare

- **Observation:** Trips grew through the quarter, and one booking type grew much faster than the rest.
- **Evidence:** Trips per day rose 21% from the first month to the last. Flex Fare supplied 47% of the rise; other trips grew 12%. The Flex Fare share stepped from 5% to 12% around 27 February.
- **Interpretation:** Two different trends are mixed in the total.
- **Business implication:** A single growth rate would overstate street demand.
- **Recommendation:** Forecast the two kinds of trip separately, and ask what changed in late February.
- **Score:** 11 of 12

## 7. 30 zones cover four trips in five

- **Observation:** Demand is concentrated in a small area.
- **Evidence:** The ten busiest zones hold 38% of pickups, and 30 of 263 zones hold 80%.
- **Interpretation:** Yellow taxis serve central Manhattan and the airports.
- **Business implication:** Good placement in a few zones covers most of the business.
- **Recommendation:** Focus placement and monitoring on these 30 zones.
- **Score:** 11 of 12

## 8. Busy hours are the worst paid per minute

- **Observation:** A minute with a passenger earns most when the city is quiet.
- **Evidence:** $1.65 at 05:00 against $1.11 at 15:00. Demand and fare per minute correlate at -0.78 across the hours.
- **Interpretation:** Traffic lowers what each minute earns.
- **Business implication:** Drivers may prefer to avoid the hours when passengers need them most.
- **Recommendation:** Check whether the rush-hour surcharge makes up for time lost in traffic.
- **Score:** 10 of 12

## 9. The JFK flat fare pays the same for very different work

- **Observation:** The price is fixed; the time is not.
- **Evidence:** The median flat-fare trip takes 30 minutes at 04:00 and 58 at 15:00.
- **Interpretation:** The afternoon trip earns about half as much per minute.
- **Business implication:** Afternoon JFK trips are the least attractive use of a driver's time.
- **Recommendation:** Review a time-of-day supplement on the flat fare.
- **Score:** 10 of 12

## 10. Thursday, not Friday, is the peak

- **Observation:** The working week is busiest on Thursday.
- **Evidence:** Thursday carries 117,397 trips a day and Friday 109,012. Thursday evenings run +14% against Friday.
- **Interpretation:** The pattern would fit fewer people in offices on Fridays; the data cannot confirm why.
- **Business implication:** A roster built around Friday is a day late.
- **Recommendation:** Move peak cover to Thursday evening.
- **Score:** 10 of 12

## 11. Late evening is the hardest time to predict

- **Observation:** Demand varies most around its normal level late at night.
- **Evidence:** 23:00 varies by 19% around normal, 11:00 by 6%. 10 of 11 sudden zone spikes fell between 22:00 and 02:00.
- **Interpretation:** Events, delayed flights and nightlife do not follow the calendar.
- **Business implication:** A fixed late roster will often be wrong.
- **Recommendation:** Keep a flexible late-evening reserve and link it to event and flight data.
- **Score:** 10 of 12

## 12. Brooklyn and the Bronx receive taxis but rarely fill them again

- **Observation:** Drop-offs far exceed pickups there.
- **Evidence:** Brooklyn has 0.28 pickups per drop-off and the Bronx 0.46. Flex Fare is already 35% of Brooklyn pickups against 8% in Manhattan.
- **Interpretation:** Most taxis return empty, as far as these records show.
- **Business implication:** Unused capacity already sits in these boroughs.
- **Recommendation:** Use Flex Fare to offer return trips from Brooklyn.
- **Score:** 10 of 12

## 13. A simple forecast is good on normal days and poor on holidays

- **Observation:** Copying last week works until the calendar changes.
- **Evidence:** The average error is 11% in clear hours, 16% in snow and 23% on holidays.
- **Interpretation:** The hard cases are few and known in advance.
- **Business implication:** A model is worth building for exceptions, not for ordinary days.
- **Recommendation:** Judge any model on holidays and storms, not only on the overall error.
- **Score:** 9 of 12

## 14. Journeys took longer once the New Year lull ended

- **Observation:** The same journey was quickest in early January and slower for the rest of the quarter.
- **Evidence:** Time for the same journey is +9% after 12 January (p = 0.019). On weekdays 13:00 worsened most, by 10%.
- **Interpretation:** Most of the change is the quiet start of January; the last month is only somewhat slower than the rest.
- **Business implication:** Plans based on early January would be too optimistic.
- **Recommendation:** Refresh travel-time assumptions monthly.
- **Score:** 8 of 12

## 15. A big snowstorm costs a day, not a week

- **Observation:** Trips fell sharply in the largest storm and returned at once.
- **Evidence:** 13 February (19 cm): -35% trips. The next day: +11%.
- **Interpretation:** Lost trips are not recovered later; demand simply returns to normal.
- **Business implication:** Supply must be back within a day.
- **Recommendation:** Plan the restart for the morning after a storm.
- **Score:** 8 of 12

## 16. Tips follow the payment screen, not the ride

- **Observation:** Many passengers tip exactly 20%, however slow the journey.
- **Evidence:** 45% of card trips tip 20.0% of the bill. The slowest fifth of journeys gets 17.9% on average, the fastest 18.6%.
- **Interpretation:** Suggested buttons probably set the amount.
- **Business implication:** Tip size is not a useful measure of service quality.
- **Recommendation:** If tip income matters, test the suggested amounts.
- **Score:** 8 of 12

## 17. Disputed trips are where revenue is lost

- **Observation:** Most refunded money comes from trips marked as disputes.
- **Evidence:** Dispute trips had $1.61M refunded, 61% of all matched refunds. 87% of them were reversed.
- **Interpretation:** Vendor 1 reports no refunds, so the true figure may be higher.
- **Business implication:** This is money already charged and then returned.
- **Recommendation:** Sample disputed trips to find the common reasons, and ask vendor 1 how it records refunds.
- **Score:** 8 of 12

## 18. Flex Fare costs more than the meter on the same route

- **Observation:** Agreed prices are higher than metered fares for similar trips.
- **Evidence:** $16.22 against $14.75 on the same routes and hours (+10%); distance differs by +3%.
- **Interpretation:** Part of the gap may be how fees are itemised.
- **Business implication:** Growth in Flex Fare may lift average fares.
- **Recommendation:** Compare total prices, fees included, before drawing conclusions on pricing.
- **Score:** 7 of 12

## Unexpected discoveries

1. Rain that has not fallen yet 'predicts' demand: rain three hours later goes with +5.6% trips, much like rain now (+5.5%). Part of the rain effect belongs to the day, not the rain.
2. 4,450 trips last 20 to 24 hours yet cover a median of 1.9 miles. 4,448 come from vendor 2: a date error, not marathon rides.
3. 96,538 trips on rate code 99, nearly all paid by card, show no tip. Leaving them out cuts the Bronx's untipped share from 96% to 58% and Brooklyn's from 69% to 15%.
4. Without Flex Fare, no clear rise in demand during rain can be shown (+3%, interval includes zero).
5. Weekday and weekend totals are not clearly different (-2,221 trips a day at weekends, p = 0.53); only the shape of the day changes.
6. In the largest snowstorm, taxis that ran were faster: the same journey took 14% less time.
7. Vendor 1 reports no refunds in three months, while 1.6% of vendor 2's rows are refunds.
8. Temperature and demand correlate at 0.39, but the link vanishes once the calendar is held fixed (+1.7% per 10 °C, interval includes zero).
9. 9,321 trips cost over $50 for under a mile. The rate code explains 98% of them.
10. 22% of trips are under one mile, and at 11:00 8% of weekday Manhattan trips are no faster than walking.

## Limitations

- Three winter months. Growth cannot be separated from season, and hot weather is not covered.
- Completed yellow taxi trips only. Unmet demand, empty mileage, app-based services and green taxis are not recorded.
- One modelled weather point for the whole city, so borough differences in weather are invisible.
- Heavy rain fell on few days and only four days had 3 cm of snow or more. Those results rest on little evidence.
- All weather results are associations. The lag test shows that part of the rain link belongs to the day.
- Tips exclude cash, Flex Fare and rate code 99. Vendor 1 reports no refunds.
- Many comparisons were made. Correction for that was applied to the hypothesis tests only.

## Data that would improve the analysis

- At least a full year of trips
- Taxi shifts or positions, to measure supply
- App-based and green taxi trips, to see whether people switch
- Flight arrivals and an events calendar, to test the late-evening spikes
- Weather by borough, and the forecasts people saw
- TLC notes on rate code 99 and Flex Fare fees
