# Track record

Live forecasts of the weekly influenza hospital admission rate per 100,000 in England
(by age band) and its regions (all ages). Forecasts are written to `data/forecasts/`
right after each Thursday UKHSA release, before the weeks they forecast are published.
Generated automatically by `flucast score`. Not an official UKHSA forecast.

Forecast rounds so far: **1**.

Two versions of the truth are scored:
- **first published**: the value in the first UKHSA release that included that week.
- **latest**: the value as it stands now, after revisions.

`rel_wis` is WIS divided by the naive baseline's WIS on the same forecasts (below 1
beats the baseline). `cover_50` and `cover_90` should be close to 0.50 and 0.90.

## Scored against first-published values

No forecasts can be scored yet.

## Scored against latest values

No forecasts can be scored yet.
