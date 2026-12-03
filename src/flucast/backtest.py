"""Rolling-origin backtest over past seasons.

For each origin week in each backtest season, every model sees only data up to
that week, then forecasts 1 to 4 weeks ahead. LightGBM is refitted every
`refit_every_weeks` origins.

Limitation (v0): truth and inputs come from the latest snapshot, so past values
include later revisions. Rebuilding as-published inputs from the weekly GOV.UK
data files is planned.
"""

from __future__ import annotations

import time

import pandas as pd

from flucast.config import load_config, repo_path
from flucast.data import season_start
from flucast.models import all_models
from flucast.score import score_forecasts, summarise


def origins_for_season(target: pd.DataFrame, season: int, cfg: dict) -> list[pd.Timestamp]:
    lo, hi = cfg["forecast"]["in_season_weeks"]
    start = season_start(season)
    weeks = pd.date_range(start + pd.Timedelta(weeks=lo), start + pd.Timedelta(weeks=hi), freq="7D")
    return [w for w in weeks if w <= target["week"].max()]


def run_backtest(target: pd.DataFrame, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or load_config()
    horizons = cfg["forecast"]["horizons"]
    refit = cfg["backtest"].get("refit_every_weeks", 1)
    frames = []
    for season in cfg["backtest"]["seasons"]:
        models = all_models(cfg)
        t0 = time.time()
        for i, origin in enumerate(origins_for_season(target, season, cfg)):
            for m in models:
                if i % refit == 0:
                    m.fit(target, origin)
                f = m.predict(target, origin, horizons)
                f["model"] = m.name
                f["forecast_date"] = origin
                frames.append(f)
        print(f"  season {season}/{season + 1 - 2000}: done in {time.time() - t0:.0f}s")
    forecasts = pd.concat(frames, ignore_index=True)
    scores = score_forecasts(forecasts, target)
    scores["season"] = [s for s in pd.to_datetime(scores["forecast_date"]).map(_season)]
    return forecasts, scores


def _season(d: pd.Timestamp) -> int:
    return d.year if d.month >= 7 else d.year - 1


def write_backtest_report(scores: pd.DataFrame, path) -> str:
    lines = [
        "# Backtest (v0)",
        "",
        "Rolling-origin backtest: each model sees only data up to the forecast week.",
        "Scored on the admission rate per 100,000 for England by age band and each region.",
        "",
        "**Caveat:** inputs and truth are the current (revised) API values, not the values",
        "published at the time. Real-time accuracy will be somewhat worse.",
        "",
        "`rel_wis` is WIS divided by the naive baseline's WIS on the same forecasts (below 1 is",
        "better). `cover_50` and `cover_90` should be close to 0.50 and 0.90.",
        "",
        "## All series, by model and horizon",
        "",
        _table(summarise(scores, ["model", "horizon"])),
        "",
        "## All series, by season",
        "",
        _table(summarise(scores, ["season", "model"])),
        "",
        "## England, all ages, by model and horizon",
        "",
        _table(summarise(scores[scores["series_id"] == "England|all"], ["model", "horizon"])),
        "",
    ]
    text = "\n".join(lines)
    path.write_text(text)
    return text


def _table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def main() -> None:
    from flucast.data import latest_target

    cfg = load_config()
    snapshot_id, target = latest_target(cfg)
    print(f"Backtesting on snapshot {snapshot_id}")
    forecasts, scores = run_backtest(target, cfg)
    out = repo_path(cfg["backtest"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(out / "forecasts.csv.gz", index=False)
    scores.to_csv(out / "scores.csv.gz", index=False)
    print(write_backtest_report(scores, repo_path("reports/backtest.md")))
