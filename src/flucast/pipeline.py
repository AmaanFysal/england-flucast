"""Live weekly pipeline: snapshot, check, forecast, score, track record."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from flucast.checks import check_raw, check_target
from flucast.config import load_config, repo_path
from flucast.data import first_published, load_snapshot, target_series
from flucast.fetch import list_snapshots, take_snapshot
from flucast.models import all_models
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


def checked_latest(cfg: dict) -> tuple[str, pd.DataFrame]:
    """Target series from the newest snapshot, after running every data check."""
    snapshots = list_snapshots(cfg=cfg)
    if not snapshots:
        raise FileNotFoundError("No snapshots found. Run `flucast snapshot` first.")
    path = snapshots[-1]
    raw = load_snapshot(path)
    check_raw(raw, cfg)
    target = target_series(raw, cfg)
    fetched_at = datetime.fromisoformat(json.loads((path / "manifest.json").read_text())["fetched_at"])
    check_target(target, fetched_at, cfg)
    return path.name, target


def load_forecasts(cfg: dict) -> pd.DataFrame:
    files = sorted(repo_path(cfg["forecast"]["forecast_dir"]).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ["target_week", "origin_week"]:
        df[c] = pd.to_datetime(df[c])
    return df


def run_forecast(cfg: dict | None = None, today: datetime | None = None, force: bool = False) -> Path | None:
    """Forecast from the newest snapshot. Skips if this data week was already forecast."""
    cfg = cfg or load_config()
    today = today or datetime.now(UTC)
    snapshot_id, target = checked_latest(cfg)
    origin = target["week"].max()

    existing = load_forecasts(cfg)
    if not force and (existing["origin_week"] == origin).any():
        print(f"Data week {origin.date()} already forecast; nothing to do.")
        return None

    fc = cfg["forecast"]
    frames = []
    for m in all_models(cfg):
        m.fit(target, origin)
        f = m.predict(target, origin, fc["horizons"])
        f["model"] = m.name
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["forecast_date"] = today.date().isoformat()
    out["model_version"] = fc["model_version"]
    out["data_snapshot"] = snapshot_id
    out["origin_week"] = origin.date().isoformat()
    out["target_week"] = pd.to_datetime(out["target_week"]).dt.date.astype(str)
    out["value"] = out["value"].round(4)
    out = out[FORECAST_COLUMNS]

    path = repo_path(fc["forecast_dir"]) / f"{today.date().isoformat()}.csv"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists but is for a different data week")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path} (data week {origin.date()})")
    return path


def run_scoring(cfg: dict | None = None) -> str:
    """Score every live forecast against the latest and the first-published values."""
    cfg = cfg or load_config()
    forecasts = load_forecasts(cfg)
    _, latest = checked_latest(cfg)
    first = first_published(cfg)

    scores_dir = repo_path(cfg["score"]["scores_dir"])
    scores_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, truth in [("latest", latest), ("first_published", first)]:
        s = score_forecasts(forecasts, truth) if not forecasts.empty else pd.DataFrame()
        if not s.empty:
            s.to_csv(scores_dir / f"scores_{name}.csv", index=False)
        results[name] = s

    text = track_record_text(forecasts, results)
    repo_path(cfg["score"]["track_record"]).write_text(text)
    return text


def track_record_text(forecasts: pd.DataFrame, results: dict[str, pd.DataFrame]) -> str:
    n_dates = forecasts["forecast_date"].nunique() if not forecasts.empty else 0
    lines = [
        "# Track record",
        "",
        "Live forecasts of the weekly influenza hospital admission rate per 100,000 in England",
        "(by age band) and its regions (all ages). Forecasts are written to `data/forecasts/`",
        "right after each Thursday UKHSA release, before the weeks they forecast are published.",
        "Generated automatically by `flucast score`. Not an official UKHSA forecast.",
        "",
        f"Forecast rounds so far: **{n_dates}**.",
        "",
        "Two versions of the truth are scored:",
        "- **first published**: the value in the first UKHSA release that included that week.",
        "- **latest**: the value as it stands now, after revisions.",
        "",
        "`rel_wis` is WIS divided by the naive baseline's WIS on the same forecasts (below 1",
        "beats the baseline). `cover_50` and `cover_90` should be close to 0.50 and 0.90.",
        "",
    ]
    for name, title in [
        ("first_published", "Scored against first-published values"),
        ("latest", "Scored against latest values"),
    ]:
        s = results.get(name)
        lines += [f"## {title}", ""]
        if s is None or s.empty:
            lines += ["No forecasts can be scored yet.", ""]
            continue
        lines += [
            f"Scored forecasts: {s['forecast_date'].nunique()} rounds, {len(s)} series-horizon pairs.",
            "",
            summarise(s, ["model", "horizon"]).to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    return "\n".join(lines)


def run_weekly(cfg: dict | None = None) -> bool:
    """Snapshot; if UKHSA published new data, score past forecasts and make new ones.

    Returns True if anything changed.
    """
    cfg = cfg or load_config()
    result = take_snapshot(cfg)
    if not result.is_new:
        print(f"No new data since snapshot {result.snapshot_id}.")
        return False
    print(f"New snapshot {result.snapshot_id}")
    run_forecast(cfg)
    from flucast.plot import plot_latest

    plot_latest(cfg)
    print(run_scoring(cfg))
    return True
