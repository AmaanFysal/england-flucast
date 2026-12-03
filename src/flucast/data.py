"""Turn raw snapshots into tidy tables.

Dates follow the API: `week` is the Monday that starts the reporting week.
"""

from __future__ import annotations

import gzip
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from flucast.config import load_config
from flucast.fetch import list_snapshots

RAW_COLUMNS = [
    "snapshot_id",
    "geography_type",
    "geography",
    "metric",
    "age",
    "sex",
    "stratum",
    "week",
    "value",
    "in_reporting_delay_period",
]


def load_snapshot(path: Path) -> pd.DataFrame:
    """All records in one snapshot, one row per (geography, metric, age, sex, stratum, week)."""
    manifest = json.loads((path / "manifest.json").read_text())
    rows = []
    for f in manifest["files"]:
        body = json.loads(gzip.decompress((path / f["path"]).read_bytes()))
        for r in body["results"]:
            rows.append(
                (
                    manifest["snapshot_id"],
                    r["geography_type"],
                    r["geography"],
                    r["metric"],
                    r["age"],
                    r["sex"],
                    r["stratum"],
                    r["date"],
                    r["metric_value"],
                    r["in_reporting_delay_period"],
                )
            )
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    df["week"] = pd.to_datetime(df["week"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype(float)
    return df


def target_series(raw: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Forecast target: admission rate for England by age band and each region for all ages.

    Columns: series_id, geography, age, week, value.
    """
    cfg = cfg or load_config()
    t = cfg["target"]
    df = raw[(raw["metric"] == t["metric"]) & (raw["sex"] == "all") & (raw["stratum"] == "default")]
    england = df[(df["geography"] == "England") & df["age"].isin(t["england_ages"])]
    regions = df[(df["geography_type"] == "UKHSA Region") & (df["age"] == "all")]
    out = pd.concat([england, regions])[["geography", "age", "week", "value"]].copy()
    out.insert(0, "series_id", out["geography"] + "|" + out["age"])
    return out.sort_values(["series_id", "week"]).reset_index(drop=True)


def latest_target(cfg: dict | None = None) -> tuple[str, pd.DataFrame]:
    """Target series from the newest snapshot, with its snapshot id."""
    snapshots = list_snapshots(cfg=cfg)
    if not snapshots:
        raise FileNotFoundError("No snapshots found. Run `flucast snapshot` first.")
    return snapshots[-1].name, target_series(load_snapshot(snapshots[-1]), cfg)


def first_published(cfg: dict | None = None) -> pd.DataFrame:
    """Value of each (series, week) in the earliest snapshot that contains it.

    Only meaningful for weeks first published after we started snapshotting.
    Columns: series_id, week, value, snapshot_id.
    """
    frames = []
    for path in list_snapshots(cfg=cfg):
        t = target_series(load_snapshot(path), cfg)
        t["snapshot_id"] = path.name
        frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["series_id", "week", "value", "snapshot_id"])
    all_ = pd.concat(frames).sort_values("snapshot_id")
    first = all_.drop_duplicates(["series_id", "week"], keep="first")
    # Weeks present in the very first snapshot were published before we started,
    # so their first-published value is unknown.
    first = first[first["snapshot_id"] != frames[0]["snapshot_id"].iloc[0]]
    return first[["series_id", "week", "value", "snapshot_id"]].reset_index(drop=True)


def season_of(week: pd.Series | pd.Timestamp) -> pd.Series | int:
    """Season label (start year). Seasons run July to June."""
    if isinstance(week, pd.Timestamp):
        return week.year if week.month >= 7 else week.year - 1
    return np.where(week.dt.month >= 7, week.dt.year, week.dt.year - 1)


def season_start(season: int) -> pd.Timestamp:
    """First Monday on or after 1 July of the season's start year."""
    d = date(season, 7, 1)
    return pd.Timestamp(d + timedelta(days=(7 - d.weekday()) % 7))


def season_week(week: pd.Series) -> pd.Series:
    seasons = pd.Series(season_of(week), index=week.index)
    starts = seasons.map(season_start)
    return ((week - starts).dt.days // 7).astype(int)
