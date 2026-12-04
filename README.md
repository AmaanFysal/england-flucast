# FluCast

[![CI](https://github.com/AmaanFysal/england-flucast/actions/workflows/ci.yml/badge.svg)](https://github.com/AmaanFysal/england-flucast/actions/workflows/ci.yml)
[![Weekly forecast](https://github.com/AmaanFysal/england-flucast/actions/workflows/weekly.yml/badge.svg)](https://github.com/AmaanFysal/england-flucast/actions/workflows/weekly.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24784293.svg)](https://doi.org/10.5281/zenodo.24784293)

Probabilistic 1 to 4 week forecasts of influenza hospital admissions in England, produced
automatically after each weekly UKHSA data release and scored against the values UKHSA
subsequently publishes.

Each Thursday the pipeline stores the new release as an immutable snapshot, refits the models,
publishes quantile forecasts for 18 series, and scores every earlier forecast whose target week
has since been published. Forecasts, scores and raw data are versioned in this repository, so
every forecast can be traced to the data it was made from and checked against the outcome.

![Latest forecast](reports/forecast_latest.png)

| | |
|---|---|
| [Latest forecast](reports/forecast_latest.md) | Rates and estimated admissions by age group and region |
| [Track record](TRACK_RECORD.md) | Live forecasts scored against first-published and revised values |
| [Backtest](reports/backtest.md) | Rolling-origin evaluation over 2023/24 to 2025/26 |
| [Paper](docs/paper/FluCast_Paper.pdf) | System design and evaluation of v0.1.0 ([10.5281/zenodo.24784293](https://doi.org/10.5281/zenodo.24784293)) |

Not an official UKHSA forecast.

## Forecast target

Weekly influenza hospital admission rate per 100,000 population, from the
[UKHSA data dashboard API](https://ukhsa-dashboard.data.gov.uk/access-our-data/getting-started):

| Geography | Age groups | Series |
|---|---|---|
| England | 00-04, 05-14, 15-44, 45-54, 55-64, 65-74, 75-84, 85+, all ages | 9 |
| 9 UKHSA regions | all ages (age breakdown not published) | 9 |

Each forecast covers horizons of 1 to 4 weeks after the latest data week, as 9 quantiles
(2.5%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 97.5%).

## Results

Rolling-origin backtest over the 2023/24, 2024/25 and 2025/26 seasons (October to April, all 18
series). At each origin, models are refitted using only data available up to that week.

| Horizon (weeks) | `lightgbm` relative WIS | `lightgbm` 90% coverage | `naive` 90% coverage |
|---|---|---|---|
| 1 | 0.81 | 0.89 | 0.93 |
| 2 | 0.68 | 0.86 | 0.94 |
| 3 | 0.56 | 0.84 | 0.94 |
| 4 | 0.46 | 0.82 | 0.92 |

- LightGBM improves on the naive baseline at every horizon, and the gain grows with horizon.
  For England all ages the relative WIS is 0.99, 0.82, 0.69 and 0.57 for horizons 1 to 4.
- Its prediction intervals are under-dispersed, increasingly so at longer horizons.
- The backtest uses revised values (see [Data limitations](#data-limitations)), so it
  overstates real-time accuracy. The [track record](TRACK_RECORD.md) scores against
  first-published values.

Full tables by horizon, season and series: [reports/backtest.md](reports/backtest.md).

### Evaluated and not adopted

Conformalised quantile regression, using leave-one-season-out residuals per horizon, raised
90% coverage to 0.95 but worsened WIS at every horizon. Errors in the calibration seasons were
larger than in the evaluation seasons, and coverage varies widely between seasons (`lightgbm`
90% coverage of 0.84, 0.92 and 0.80). A block-wise variant that keeps each season's earlier
weeks in training gave the same result.

## Method

### Data vintages

The API serves only the latest revision of each value, and recent weeks are revised upwards as
late reports arrive (week starting 9 November 2026: first published as 4.68, later 5.03). Every
fetch is therefore stored unchanged as a dated snapshot in `data/raw/`, with a sha256 per page.
The first snapshot containing a week provides its first-published value, which is the truth
used for live scoring.

### Models

| Model | Description |
|---|---|
| `naive` | Persistence: future weeks equal the latest week. Intervals come from the series' historical in-season weekly log changes, symmetrised and resampled. |
| `seasonal` | Climatology: the distribution of past seasons' values at the same season week (plus or minus one week). |
| `lightgbm` | Quantile regression with LightGBM, one model per quantile, pooled across series and horizons. The target is the change in `log(rate + 0.1)` from the origin week. Features: current level, 1, 2, 3 and 4 week growth, distance below the 8-week maximum, season week (raw and Fourier terms), horizon and series. |
| `lightgbm_v2` | `lightgbm` trained without labels from the 2 most recent weeks, which are provisional at forecast time. Runs alongside `lightgbm` for a live comparison: revised data contains no provisional weeks, so the backtest measures only the cost of the lost data (relative WIS 0.89 against 0.81 at 1 week, equal at 2 to 4 weeks). |

Seasons 2020/21 and 2021/22 (negligible influenza under COVID-19 measures) are excluded from
training and from the baselines. Every forecast row records `model_version` and the
`data_snapshot` it was made from. Models are deterministic for a given snapshot and config.

### Evaluation

- **WIS** (weighted interval score), the proper scoring rule for quantile forecasts used by the
  CDC FluSight challenge. Lower is better.
- **Relative WIS**: mean WIS divided by the naive baseline's mean WIS over the same
  (series, origin, horizon) set. Below 1 beats the baseline.
- **Coverage**: empirical coverage of the 50% and 90% central intervals.

Live forecasts are scored twice: against the first-published value of each target week, and
against its latest revision.

## Pipeline

[`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs on Thursday afternoons, with
retries into Friday morning to cover late releases.

1. **Snapshot.** Fetch every configured series. A snapshot is written only if the data changed,
   and is committed before any later step runs, so a downstream failure cannot lose a release.
2. **Validate.** Release-level problems fail the run: duplicate rows, non-Monday weeks,
   negative values, stale data, a row count that disagrees with the API's own count, or more
   than 3 series with problems. A problem confined to one series (missing, behind the latest
   week, or a gap in recent weeks) excludes that series from the round.
3. **Forecast.** Refit all models and forecast from the latest data week. A round that already
   exists is not recomputed, so the job is idempotent and a retry completes an unfinished
   round.
4. **Report.** Write the chart and forecast tables for the model set in `[report]` in
   `config.toml`. Admission counts apply the forecast rate to ONS mid-2025 population
   estimates.
5. **Score.** Score all forecasts whose target weeks are published and rewrite
   `TRACK_RECORD.md`.
6. **Commit.** Commit forecasts, reports and scores. Pushes rebase onto concurrent commits and
   retry.

CI ([`ci.yml`](.github/workflows/ci.yml)) runs ruff and the test suite on every push. Tests
cover leakage (changing data after the origin must not change a forecast), quantile ordering,
WIS against its interval definition, data validation, snapshot storage, and the end-to-end
weekly pipeline on synthetic releases.

## Data limitations

- **Revisions.** Inputs and truth in the backtest are current values, not as-published values.
  Real-time accuracy is lower than the backtest suggests.
- **Coverage gaps.** Regional series begin in September 2020 and are missing many summer weeks.
  West Midlands has almost no data before 2026/27, so it is forecast but not backtested.
- **Upstream duplicate.** The ICU/HDU series has two values for England in the week starting
  1 January 2018. It is recorded in `config.toml` as a known issue; any other duplicate fails
  validation.

## Running locally

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run flucast snapshot     # fetch and store a snapshot if the data changed
uv run flucast check        # validate the latest snapshot and list excluded series
uv run flucast forecast     # forecast from the latest snapshot
uv run flucast plot         # reports/forecast_latest.png
uv run flucast report       # reports/forecast_latest.md
uv run flucast score        # score live forecasts and rewrite TRACK_RECORD.md
uv run flucast backtest     # rolling-origin backtest: data/backtest/ and reports/backtest.md
uv run pytest
```

All settings live in [`config.toml`](config.toml).

## Repository layout

```
config.toml        settings for fetching, modelling, scoring and reporting
src/flucast/       fetch, data, checks, features, models, backtest, score, plot, report, pipeline, cli
tests/             unit and end-to-end tests
notebooks/         data exploration and a step-by-step walkthrough of the pipeline
data/raw/          immutable API snapshots, one folder per fetch
data/forecasts/    one CSV per forecast round
data/scores/       live scores
data/backtest/     backtest forecasts and scores
reports/           latest forecast, chart and backtest report
docs/paper/        paper source and PDF
```

## Roadmap

- Reconstruct as-published history from the weekly GOV.UK surveillance data files, so that
  backtests use only values available at the time.
- Interval calibration that is stable across seasons.
- Weather (Open-Meteo) and school holiday features.
- Peak timing: probability that the peak has passed, from sampled trajectories.

## Citation

```bibtex
@misc{fysal_flucast,
  author    = {Fysal, Amaan},
  title     = {FluCast: Weekly Probabilistic Forecasts of Influenza Hospital Admissions in England,
               Scored Against First-Published Data},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24784293},
  url       = {https://doi.org/10.5281/zenodo.24784293}
}
```

## License

Code: [MIT](LICENSE). Data: UKHSA data dashboard, used under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
