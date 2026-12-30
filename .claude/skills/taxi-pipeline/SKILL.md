---
name: taxi-pipeline
description: Use when working in this repo on the NYC taxi and weather pipeline - building or running a stage, changing a cleaning rule, model or data check, adding a month, investigating row counts or a failed run, or updating the README.
---

# Taxi & weather pipeline

## Start here
1. Read the Status table in `README.md` to see which stages exist. Do not run or document a command as working until its stage is done.
2. Read the design in `docs/superpowers/specs/` for decisions and the plan in `docs/superpowers/plans/` for the next task, exact names and expected results.

## Rules that are easy to break
- **Taxi times are New York local; weather is UTC.** Convert with the `America/New_York` zone, never a fixed offset: clocks change on 2024-03-10.
- **TLC has no trip ID.** Use the key defined in the design.
- **Refunds:** a negative row matching a trip is netted against its revenue. The trip still counts for demand and duration.
- **Never drop or impute missing passenger counts.** Their share rises each month and, in March, is higher on wet days, so dropping them biases the weather results.
- **Use `total_amount` for revenue.** The individual charges often do not add up to it.
- **Row accounting must balance:** raw = kept + rejected + duplicates. For Jan-Mar 2024: 9,554,778 = 9,436,036 + 118,741 + 1. If a count differs, find out why; do not edit the expected number to match.
- `hours` is a reserved word in the pinned DuckDB version. Alias columns with `as`.
- Keep the pinned versions. dbt 2.0 failed to install here.
- `data/` and `logs/` are git-ignored. Do not commit them or the assignment PDF.
- Do not add an orchestrator, Docker or dbt packages. The brief warns against over-engineering.

## Changing a cleaning rule
Update all of these together: the evidence in the raw data notebook, the dbt model, a fixture row and test, the design's rule table, and the README's counts.

## Adding a month
Months use `YYYY-MM`. Weather needs one extra day after month end, because the last local evening falls on the next UTC day. Recheck key uniqueness and row accounting: both are verified only for Jan-Mar 2024.

## After finishing a stage
Update the README's Status table and commands, and this skill if a rule or workflow changed. Run every command you document.
