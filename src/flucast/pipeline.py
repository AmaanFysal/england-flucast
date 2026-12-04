"""Live weekly pipeline: snapshot, check, forecast, score, track record."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from flucast.checks import check_raw, check_target
from flucast.config import repo_path
from flucast.data import first_published, load_snapshot, target_series
from flucast.features import complete_weeks, series_categories
from flucast.fetch import list_snapshots, take_snapshot
from flucast.models import all_models
from flucast.plot import plot_round
from flucast.report import forecast_report
from flucast.score import score_forecasts, summarise

FORECAST_COLUMNS = [
    "forecast_date",
    "model",
    "model_version",
    "data_snapshot",
    "origin_week",
    "series_id",
    "horizon",
    "target_week",
    "quantile",
    "value",
]
PLOT_PATH = "reports/forecast_latest.png"
REPORT_PATH = "reports/forecast_latest.md"
SCORE_DECIMALS = 6


@dataclass(frozen=True)
class Release:
    snapshot_id: str
    target: pd.DataFrame
    skipped: dict[str, str]  # series_id -> reason it is not forecast this round


def latest_release(cfg: dict) -> Release:
    """Target series from the newest snapshot, after running every data check."""
    snapshots = list_snapshots(cfg)
    if not snapshots:
        raise FileNotFoundError("No snapshots found. Run `flucast snapshot` first.")
    path = snapshots[-1]
    raw = load_snapshot(path)
    check_raw(raw, cfg)
    target = target_series(raw, cfg)
    fetched_at = datetime.fromisoformat(json.loads((path / "manifest.json").read_text())["fetched_at"])
    skipped = check_target(target, fetched_at, cfg)
    return Release(path.name, target, skipped)


def checked_latest(cfg: dict) -> tuple[str, pd.DataFrame]:
    """Snapshot id and target series from the newest snapshot, after running every data check."""
    release = latest_release(cfg)
    return release.snapshot_id, release.target


def load_forecasts(cfg: dict) -> pd.DataFrame:
    files = sorted(repo_path(cfg["forecast"]["forecast_dir"]).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=FORECAST_COLUMNS).astype(
            {"origin_week": "datetime64[ns]", "target_week": "datetime64[ns]"}
        )
    return pd.concat([pd.read_csv(f, parse_dates=["origin_week", "target_week"]) for f in files], ignore_index=True)


def run_forecast(cfg: dict, today: datetime | None = None, force: bool = False) -> None:
    """Forecast from the newest snapshot, unless this data week already has a forecast."""
    today = today or datetime.now(UTC)
    release = latest_release(cfg)
    snapshot_id, target = release.snapshot_id, release.target
    origin = target["week"].max()
    if not force and (load_forecasts(cfg)["origin_week"] == origin).any():
        print(f"Data week {origin.date()} already forecast; nothing to do.")
        return

    fc = cfg["forecast"]
    frames = []
    for m in all_models(cfg):
        m.fit(target, origin)
        frames.append(m.predict(target, origin, fc["horizons"]).assign(model=m.name))
    for sid, reason in release.skipped.items():
        print(f"Not forecast this round: {sid} ({reason})")
    out = pd.concat(frames, ignore_index=True)
    # Training still uses a skipped series' history; only its forecasts are dropped.
    out = out[~out["series_id"].isin(release.skipped)].assign(
        forecast_date=today.date().isoformat(),
        model_version=fc["model_version"],
        data_snapshot=snapshot_id,
        origin_week=origin.date().isoformat(),
    )
    out["target_week"] = out["target_week"].dt.date.astype(str)
    out["value"] = out["value"].round(4)

    # One file per round, named by forecast date and the newest data week it used.
    path = repo_path(fc["forecast_dir"]) / f"{today.date().isoformat()}_data-{origin.date().isoformat()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out[FORECAST_COLUMNS].to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path} (data week {origin.date()})")


def latest_round(cfg: dict) -> pd.DataFrame:
    """The report model's forecasts from the newest round."""
    forecasts = load_forecasts(cfg)
    newest = forecasts["origin_week"] == forecasts["origin_week"].max()
    return forecasts[newest & (forecasts["model"] == cfg["report"]["model"])]


def run_plot(cfg: dict) -> str:
    """Chart the newest forecast round."""
    _, target = checked_latest(cfg)
    out = repo_path(PLOT_PATH)
    plot_round(complete_weeks(target), latest_round(cfg), series_categories(cfg), out)
    return str(out)


def run_report(cfg: dict) -> str:
    """Write the plain-language summary of the newest forecast round."""
    _, target = checked_latest(cfg)
    out = repo_path(REPORT_PATH)
    out.write_text(forecast_report(target, latest_round(cfg), cfg))
    return str(out)


def run_scoring(cfg: dict) -> str:
    """Score every live forecast against the latest and the first-published values."""
    forecasts = load_forecasts(cfg)
    _, latest = checked_latest(cfg)
    scores = {
        "first_published": score_forecasts(forecasts, first_published(cfg)),
        "latest": score_forecasts(forecasts, latest),
    }
    scores_dir = repo_path(cfg["score"]["scores_dir"])
    scores_dir.mkdir(parents=True, exist_ok=True)
    for name, s in scores.items():
        # Rounded so that rescoring on a different machine, where floating-point results can
        # differ in the last digits, rewrites identical files.
        floats = s.select_dtypes("float").columns
        s.assign(**s[floats].round(SCORE_DECIMALS)).to_csv(scores_dir / f"scores_{name}.csv", index=False)

    text = track_record_text(forecasts, scores)
    repo_path(cfg["score"]["track_record"]).write_text(text)
    return text


def track_record_text(forecasts: pd.DataFrame, scores: dict[str, pd.DataFrame]) -> str:
    lines = [
        "# Track record",
        "",
        "Live forecasts of the weekly influenza hospital admission rate per 100,000 in England",
        "(by age band) and its regions (all ages). Each round is committed to `data/forecasts/`",
        "after the Thursday UKHSA release and before the weeks it forecasts are published.",
        "Generated by `flucast score`. Not an official UKHSA forecast.",
        "",
        f"Forecast rounds: **{forecasts['origin_week'].nunique()}**.",
        "",
        "Each forecast is scored against two versions of the truth:",
        "- **first published**: the value in the first UKHSA release that included that week.",
        "- **latest**: the value as it stands now, after revisions.",
        "",
        "`rel_wis` is WIS divided by the naive baseline's WIS on the same forecasts (below 1",
        "beats the baseline). `log_wis` and `rel_log_wis` are the same on the log(rate + 1) scale,",
        "which weights relative errors equally at high and low rates. `ae_median` is the absolute",
        "error of the median. `cover_50` and `cover_90` should be close to 0.50 and 0.90.",
        "",
    ]
    titles = {"first_published": "Scored against first-published values", "latest": "Scored against latest values"}
    for name, title in titles.items():
        s = scores[name]
        lines += [f"## {title}", ""]
        if s.empty:
            lines += ["No target weeks published.", ""]
            continue
        lines += [
            f"Rounds scored: {s['origin_week'].nunique()}. Forecasts scored: {len(s)}.",
            "",
            summarise(s, ["model", "horizon"]).to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    return "\n".join(lines)


def run_weekly(cfg: dict) -> None:
    """Snapshot, then forecast, chart, report and score.

    Forecasting does nothing if the newest data week already has a forecast, so this is
    safe to run repeatedly, and a run that failed after its snapshot is completed by the next.
    """
    result = take_snapshot(cfg)
    print(f"{'New' if result.is_new else 'No new data since'} snapshot {result.snapshot_id}")
    run_forecast(cfg)
    run_plot(cfg)
    run_report(cfg)
    print(run_scoring(cfg))
