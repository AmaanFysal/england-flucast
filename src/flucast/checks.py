"""Data checks. Any failure raises DataCheckError listing every problem found."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from flucast.config import load_config


class DataCheckError(Exception):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Data checks failed:\n" + "\n".join(f"  - {p}" for p in problems))


def check_raw(raw: pd.DataFrame, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    problems = []
    key = ["geography", "metric", "age", "sex", "stratum", "week"]
    dupes = raw[raw.duplicated(key, keep=False)]
    labels = (
        dupes["geography"] + "|" + dupes["metric"] + "|" + dupes["age"] + "|" + dupes["week"].dt.strftime("%Y-%m-%d")
    )
    unexpected = sorted(set(labels) - set(cfg["snapshot"].get("allowed_duplicates", [])))
    if unexpected:
        problems.append(f"duplicate records for the same series and week: {unexpected}")
    not_monday = (raw["week"].dt.day_of_week != 0).sum()
    if not_monday:
        problems.append(f"{not_monday} records whose week does not start on a Monday")
    values = raw["value"].dropna()
    if (~np.isfinite(values)).any() or (values < 0).any():
        problems.append("negative or non-finite metric values")
    positivity = raw[raw["metric"].str.contains("positivity")]["value"].dropna()
    if (positivity > 100).any():
        problems.append("positivity above 100%")
    if problems:
        raise DataCheckError(problems)


def check_target(target: pd.DataFrame, fetched_at: datetime, cfg: dict | None = None, recent_weeks: int = 8) -> None:
    """Checks on the forecast target. `fetched_at` is when the snapshot was taken.

    Regional series have long gaps in past summers (and West Midlands has almost no
    history before 2026), so continuity is only required for the most recent weeks,
    which the lag features need.
    """
    cfg = cfg or load_config()
    problems = []

    expected = {f"England|{a}" for a in cfg["target"]["england_ages"]}
    expected |= {f"{r}|all" for r in cfg["snapshot"]["regions"]}
    missing = expected - set(target["series_id"])
    if missing:
        problems.append(f"missing series: {sorted(missing)}")

    if target["value"].isna().any():
        bad = target[target["value"].isna()]
        problems.append(f"{len(bad)} missing target values, e.g. {bad.iloc[0].to_dict()}")

    latest = target.groupby("series_id")["week"].max()
    if latest.nunique() > 1:
        problems.append(f"series end on different weeks: {latest.value_counts().to_dict()}")

    newest = target["week"].max()
    age_days = (pd.Timestamp(fetched_at.date()) - newest).days
    if age_days > cfg["snapshot"]["max_data_age_days"]:
        problems.append(f"newest data week {newest.date()} is {age_days} days old at fetch time")

    cutoff = newest - pd.Timedelta(weeks=recent_weeks)
    for sid, g in target[target["week"] > cutoff].groupby("series_id"):
        gaps = g["week"].diff().dropna()
        if (gaps != pd.Timedelta(weeks=1)).any():
            problems.append(f"{sid}: gap or repeat in weekly data within the last {recent_weeks} weeks")

    if problems:
        raise DataCheckError(problems)
