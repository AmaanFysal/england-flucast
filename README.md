# FluCast

Weekly probabilistic forecasts of influenza hospital admissions in England, scored in public
against what UKHSA later publishes.

Every Thursday UKHSA releases new surveillance data. FluCast saves that release unchanged,
forecasts the next four weeks with prediction intervals, and scores its earlier forecasts
against the new data. Forecasts, scores and the raw data are committed to this repository, so
the record of what was predicted, and when, is public.

**Status: v0.** Live since 3 December 2026, during the 2026/27 season. Not an official UKHSA
forecast.

- [Track record](TRACK_RECORD.md): live forecasts scored against published data
- [Backtest](reports/backtest.md): three past seasons
- [Latest forecast chart](reports/forecast_latest.png)
- [Paper](docs/paper/FluCast_Paper.pdf): system design and backtest results.
  DOI: [10.5281/zenodo.24784293](https://doi.org/10.5281/zenodo.24784293)

## What is forecast

The weekly influenza hospital admission rate per 100,000 people, from the
[UKHSA data dashboard API](https://ukhsa-dashboard.data.gov.uk/access-our-data/getting-started):

- England, by age band (00-04, 05-14, 15-44, 45-54, 55-64, 65-74, 75-84, 85+) and all ages
- each of the 9 UKHSA regions, all ages

Region by age is not published. Forecasts are for 1 to 4 weeks after the newest data week,
given as 9 quantiles (2.5% to 97.5%).

## Models

| Model | Description |
|---|---|
| `naive` | Next weeks equal the latest week. The range comes from the series' past in-season weekly changes on the log scale, mirrored and resampled. |
| `seasonal` | The spread of past seasons' values at the same point in the season (plus or minus one week). |
| `lightgbm` | LightGBM quantile regression on the log change, pooled across series and horizons. Features: latest level, recent weekly growth, distance below the 8-week high, season week, series. |

Every forecast row records the model version (`model_version`) and the snapshot it was made
from (`data_snapshot`).

## Scoring

- **WIS** (weighted interval score), the standard score for quantile forecasts used by the US
  CDC FluSight challenge. Lower is better.
- **Relative WIS**: WIS divided by the naive baseline's WIS on the same forecasts. Below 1 beats
  the baseline.
- **Coverage**: how often the 50% and 90% intervals contained the observed value.

Live forecasts are scored twice: against the first published value for each week, and against
the latest (revised) value.

## Backtest (v0)

Rolling-origin backtest over 2023/24, 2024/25 and 2025/26 (October to April), all 18 series.
Each model sees only data up to the forecast week.

| Horizon (weeks) | LightGBM relative WIS | LightGBM 90% coverage | Naive 90% coverage |
|---|---|---|---|
| 1 | 0.81 | 0.89 | 0.93 |
| 2 | 0.68 | 0.86 | 0.94 |
| 3 | 0.56 | 0.84 | 0.94 |
| 4 | 0.46 | 0.82 | 0.92 |

For England all ages at 1 week ahead, LightGBM and naive score about the same (0.99). The
LightGBM intervals are somewhat too narrow. These figures use revised data (see below), so
real-time accuracy will be lower. Full tables: [reports/backtest.md](reports/backtest.md).

## Data notes

- **Revisions.** The API returns only current values. Recent weeks are revised upwards as late
  reports arrive: week starting 9 November 2026 was first published as 4.68 and later shown as
  5.03. Each fetch is therefore stored as a dated snapshot in `data/raw/`.
- **Gaps.** Regional series start in September 2020 and miss many summer weeks. West Midlands
  has almost no data before the 2026/27 season, so it is forecast but not backtested.
- **Excluded seasons.** 2020/21 and 2021/22 (almost no flu under COVID-19 measures) are left out
  of training and baselines.
- **Upstream duplicate.** The ICU/HDU series has two values for England, week starting
  1 January 2018. It is listed in `config.toml` as a known issue; any new duplicate fails the
  checks.

## How it runs

`.github/workflows/weekly.yml` runs on Thursday afternoons (with retries into Friday morning):

1. `flucast snapshot` fetches every configured series and stores it unchanged (gzipped, with a
   sha256 per page), unless nothing changed since the last snapshot. A new snapshot is
   committed straight away, so a later failure never loses a release.
2. Data checks run. A problem with the release as a whole fails the job: duplicates, non-Monday
   weeks, negative values, stale data, a row count that differs from the API's own count, or
   more than 3 series with problems. A problem with one series (missing, behind the newest
   week, or a gap in recent weeks) leaves that series out of the week's forecast.
3. All three models are refitted and forecast from the newest data week. If that week already
   has a forecast, nothing is done, so a later run finishes any round an earlier run left.
4. Past forecasts are scored and `TRACK_RECORD.md` is rewritten.
5. The job commits the forecast, chart and scores. Pushes rebase onto any newer commits and
   retry.

## Running locally

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run flucast snapshot     # fetch and store a snapshot (skipped if unchanged)
uv run flucast check        # data checks on the newest snapshot, lists skipped series
uv run flucast forecast     # forecast from the newest snapshot
uv run flucast score        # score live forecasts, rewrite TRACK_RECORD.md
uv run flucast plot         # reports/forecast_latest.png
uv run flucast backtest     # about 2 minutes
uv run pytest
```

All settings are in [`config.toml`](config.toml).

## Layout

```
config.toml            all settings
src/flucast/           cli, fetch, data, checks, features, models, score, backtest, pipeline, plot
tests/                 pytest suite
notebooks/             exploration
data/raw/              one folder per snapshot, raw API responses
data/forecasts/        one CSV per forecast date
data/scores/           live scores
data/backtest/         backtest forecasts and scores
reports/               backtest report and latest forecast chart
```

## Planned

- Rebuild as-published history from the weekly GOV.UK surveillance data files, so backtests
  use only values known at the time.
- Weather (Open-Meteo) and school holiday features.
- Peak timing: probability that the peak has passed, from sampled trajectories.
- Interval calibration.
