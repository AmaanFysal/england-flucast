"""Data checks.

Problems with the release as a whole raise DataCheckError listing every problem found.
Problems with a single series are returned by `check_target` so that series can be skipped.
"""

from datetime import datetime

import numpy as np
import pandas as pd

from flucast.features import series_categories


class DataCheckError(Exception):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Data checks failed:\n" + "\n".join(f"  - {p}" for p in problems))


def check_raw(raw: pd.DataFrame, cfg: dict) -> None:
    problems = []
    key = ["geography", "metric", "age", "sex", "stratum", "week"]
    dupes = raw[raw.duplicated(key, keep=False)]
    labels = (
        dupes["geography"] + "|" + dupes["metric"] + "|" + dupes["age"] + "|" + dupes["week"].dt.strftime("%Y-%m-%d")
    )
    unexpected = sorted(set(labels) - set(cfg["snapshot"]["allowed_duplicates"]))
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


def check_target(target: pd.DataFrame, fetched_at: datetime, cfg: dict, recent_weeks: int = 8) -> dict[str, str]:
    """Checks on the forecast target. `fetched_at` is when the snapshot was taken.

    A problem with the release as a whole raises DataCheckError. A problem with a single
    series (missing from the release, behind the newest week, or a gap in recent weeks) is
    returned as {series_id: reason}; those series are not forecast this round, so one
    region's gap does not stop the others. If more than `max_skipped_series` series have
    problems, the release is treated as incomplete and the check fails.

    Regional series have long gaps in past summers (and West Midlands has almost no
    history before 2026), so continuity is only required for the most recent weeks,
    which the lag features need.
    """
    problems = []
    present = set(target["series_id"])
    skipped = {sid: "missing from the release" for sid in series_categories(cfg) if sid not in present}

    newest = target["week"].max()
    age_days = (pd.Timestamp(fetched_at.date()) - newest).days
    if age_days > cfg["snapshot"]["max_data_age_days"]:
        problems.append(f"newest data week {newest.date()} is {age_days} days old at fetch time")

    cutoff = newest - pd.Timedelta(weeks=recent_weeks)
    for sid, g in target.groupby("series_id"):
        reasons = []
        if g["week"].max() < newest:
            reasons.append(f"latest week is {g['week'].max().date()}, not {newest.date()}")
        recent = g[g["week"] > cutoff]
        if recent["value"].isna().any():
            reasons.append(f"missing values within the last {recent_weeks} weeks")
        if (recent["week"].diff().dropna() != pd.Timedelta(weeks=1)).any():
            reasons.append(f"gap or repeat in weekly data within the last {recent_weeks} weeks")
        if reasons:
            skipped[sid] = "; ".join(reasons)

    limit = cfg["snapshot"]["max_skipped_series"]
    if len(skipped) > limit:
        problems.append(f"{len(skipped)} series have problems (more than {limit} allowed): {skipped}")
    if problems:
        raise DataCheckError(problems)
    return skipped
