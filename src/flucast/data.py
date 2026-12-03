"""Turn raw snapshots into tidy tables.

Dates follow the API: `week` is the Monday that starts the reporting week.
"""

import gzip
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from flucast.fetch import list_snapshots

API_FIELDS = {
    "geography_type": "geography_type",
    "geography": "geography",
    "metric": "metric",
    "age": "age",
    "sex": "sex",
    "stratum": "stratum",
    "date": "week",
    "metric_value": "value",
    "in_reporting_delay_period": "in_reporting_delay_period",
}


def load_snapshot(path: Path) -> pd.DataFrame:
    """All records in one snapshot, one row per (geography, metric, age, sex, stratum, week)."""
    manifest = json.loads((path / "manifest.json").read_text())
    records = []
    for f in manifest["files"]:
        records += json.loads(gzip.decompress((path / f["path"]).read_bytes()))["results"]
    df = pd.DataFrame.from_records(records, columns=list(API_FIELDS)).rename(columns=API_FIELDS)
    df["week"] = pd.to_datetime(df["week"])
    df["value"] = df["value"].astype(float)
    return df


def target_series(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Admission rate for England by age band and for each region (all ages).

    Columns: series_id, geography, age, week, value.
    """
    t = cfg["target"]
    df = raw[(raw["metric"] == t["metric"]) & (raw["sex"] == "all") & (raw["stratum"] == "default")]
    england = df[(df["geography"] == "England") & df["age"].isin(t["england_ages"])]
    regions = df[(df["geography_type"] == "UKHSA Region") & (df["age"] == "all")]
    out = pd.concat([england, regions])[["geography", "age", "week", "value"]]
    out.insert(0, "series_id", out["geography"] + "|" + out["age"])
    return out.sort_values(["series_id", "week"]).reset_index(drop=True)


def first_published(cfg: dict) -> pd.DataFrame:
    """Value of each (series, week) in the earliest snapshot that contains it.

    Weeks already in the first snapshot were published before snapshotting began,
    so their first-published value is unknown and they are left out.
    Columns: series_id, week, value, snapshot_id.
    """
    snapshots = list_snapshots(cfg)
    frames = [target_series(load_snapshot(p), cfg).assign(snapshot_id=p.name) for p in snapshots]
    if not frames:
        return pd.DataFrame(columns=["series_id", "week", "value", "snapshot_id"]).astype({"week": "datetime64[ns]"})
    first = pd.concat(frames).drop_duplicates(["series_id", "week"], keep="first")
    first = first[first["snapshot_id"] != snapshots[0].name]
    return first[["series_id", "week", "value", "snapshot_id"]].reset_index(drop=True)


def season_of(week: pd.Series) -> pd.Series:
    """Season label (its start year). Seasons run July to June."""
    return week.dt.year - (week.dt.month < 7)


def season_start(season: int) -> pd.Timestamp:
    """First Monday on or after 1 July of the season's start year."""
    d = date(season, 7, 1)
    return pd.Timestamp(d + timedelta(days=(7 - d.weekday()) % 7))


def season_week(week: pd.Series) -> pd.Series:
    """Weeks since the start of the season."""
    starts = season_of(week).map(season_start)
    return (week - starts).dt.days // 7
