"""Feature frame for the gradient boosting model.

One row per (series, origin week, horizon). Everything is on the log scale:
ly = log(rate + log_offset). The label is the change ly(origin + h weeks) - ly(origin).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flucast.data import season_of, season_week

FEATURES = ["ly0", "d1", "d2", "d3", "d4w", "below_max8", "horizon", "sw_sin", "sw_cos", "sw", "series"]


def complete_weeks(target: pd.DataFrame) -> pd.DataFrame:
    """Reindex each series to a full weekly grid. Missing weeks get NaN values."""
    out = []
    for sid, g in target.groupby("series_id", sort=True):
        weeks = pd.date_range(g["week"].min(), g["week"].max(), freq="7D")
        full = g.set_index("week")[["value"]].reindex(weeks)
        full.index.name = "week"
        full["series_id"] = sid
        out.append(full.reset_index())
    return pd.concat(out, ignore_index=True)[["series_id", "week", "value"]]


def series_categories(cfg: dict) -> list[str]:
    ids = [f"England|{a}" for a in cfg["target"]["england_ages"]]
    return ids + [f"{r}|all" for r in cfg["snapshot"]["regions"]]


def make_frame(target: pd.DataFrame, horizons: list[int], cfg: dict) -> pd.DataFrame:
    """Features for every origin week; `y` is NaN where the future value is not known."""
    off = cfg["forecast"]["log_offset"]
    grid = complete_weeks(target)
    grid["ly"] = np.log(grid["value"] + off)
    g = grid.groupby("series_id")["ly"]
    base = grid[["series_id", "week"]].copy()
    base["ly0"] = grid["ly"]
    base["d1"] = grid["ly"] - g.shift(1)
    base["d2"] = g.shift(1) - g.shift(2)
    base["d3"] = g.shift(2) - g.shift(3)
    base["d4w"] = grid["ly"] - g.shift(4)
    base["below_max8"] = g.transform(lambda s: s.rolling(8, min_periods=8).max()) - grid["ly"]

    frames = []
    for h in horizons:
        f = base.copy()
        f["horizon"] = h
        f["target_week"] = f["week"] + pd.Timedelta(weeks=h)
        f["y"] = g.shift(-h) - grid["ly"]
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)

    sw = season_week(frame["target_week"])
    frame["sw"] = sw
    frame["sw_sin"] = np.sin(2 * np.pi * sw / 52)
    frame["sw_cos"] = np.cos(2 * np.pi * sw / 52)
    frame["origin_season"] = season_of(frame["week"])
    frame["target_season"] = season_of(frame["target_week"])
    frame["series"] = pd.Categorical(frame["series_id"], categories=series_categories(cfg))
    return frame


def training_rows(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows with complete features and a known label, outside excluded seasons."""
    excluded = cfg["forecast"]["excluded_seasons"]
    keep = frame.dropna(subset=[c for c in FEATURES if c != "series"] + ["y"])
    keep = keep[~keep["origin_season"].isin(excluded) & ~keep["target_season"].isin(excluded)]
    return keep
