"""Forecast models. Each returns quantiles for every series and horizon.

Every model only sees data up to the origin week, so the same code serves
live forecasts and backtests.

Output columns: series_id, horizon, target_week, quantile, value.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from flucast.data import season_of, season_start, season_week
from flucast.features import FEATURES, NUMERIC_FEATURES, complete_weeks, make_frame, training_rows

OUTPUT_COLUMNS = ["series_id", "horizon", "target_week", "quantile", "value"]
MIN_TRAINING_ROWS = 200


def _rows(sid: str, origin: pd.Timestamp, h: int, quantiles, values) -> list[tuple]:
    tw = origin + pd.Timedelta(weeks=h)
    return [(sid, h, tw, q, float(v)) for q, v in zip(quantiles, values, strict=True)]


class NaiveModel:
    """Next weeks equal this week, with a range from past week-to-week changes.

    A random walk on the log scale: past in-season weekly log changes for the series
    are mirrored (so the median stays at the last value) and resampled h times.
    """

    name = "naive"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, target: pd.DataFrame, cutoff: pd.Timestamp) -> None:
        pass

    def predict(self, target: pd.DataFrame, origin: pd.Timestamp, horizons: list[int]) -> pd.DataFrame:
        fc = self.cfg["forecast"]
        off, qs = fc["log_offset"], fc["quantiles"]
        lo, hi = fc["in_season_weeks"]
        grid = complete_weeks(target[target["week"] <= origin])
        grid["ly"] = np.log(grid["value"] + off)
        grid["d"] = grid.groupby("series_id")["ly"].diff()
        usable = (
            grid["d"].notna()
            & season_week(grid["week"]).between(lo, hi)
            & ~season_of(grid["week"]).isin(fc["excluded_seasons"])
        )
        diffs = grid[usable]
        pooled = diffs["d"].to_numpy()
        rng = np.random.default_rng(fc["seed"])

        rows = []
        for sid, g in grid.groupby("series_id"):
            last = g[g["week"] == origin]["value"]
            if last.empty or last.isna().all():
                continue
            last = float(last.iloc[0])
            d = diffs[diffs["series_id"] == sid]["d"].to_numpy()
            if len(d) < 20:
                d = pooled
            mirrored = np.concatenate([d, -d])
            for h in horizons:
                sums = rng.choice(mirrored, size=(fc["naive_samples"], h)).sum(axis=1)
                vals = np.exp(np.log(last + off) + np.quantile(sums, qs)) - off
                vals = np.clip(vals, 0, None)
                vals[qs.index(0.5)] = last
                rows += _rows(sid, origin, h, qs, vals)
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


class SeasonalModel:
    """The spread of past seasons' values at the same point in the season (+/- 1 week)."""

    name = "seasonal"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, target: pd.DataFrame, cutoff: pd.Timestamp) -> None:
        pass

    def predict(self, target: pd.DataFrame, origin: pd.Timestamp, horizons: list[int]) -> pd.DataFrame:
        fc = self.cfg["forecast"]
        qs = fc["quantiles"]
        hist = target[target["week"] <= origin].copy()
        hist["season"] = season_of(hist["week"])
        hist["sw"] = season_week(hist["week"])
        hist = hist[~hist["season"].isin(fc["excluded_seasons"])]

        rows = []
        for sid, g in hist.groupby("series_id"):
            if g[g["week"] == origin].empty:
                continue
            for h in horizons:
                tw = origin + pd.Timedelta(weeks=h)
                tw_season = tw.year - (tw.month < 7)
                tw_sw = (tw - season_start(tw_season)).days // 7
                past = g[(g["season"] < tw_season) & g["sw"].between(tw_sw - 1, tw_sw + 1)]
                if past["season"].nunique() < 2:
                    continue
                rows += _rows(sid, origin, h, qs, np.quantile(past["value"], qs))
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


class LightGBMModel:
    """Gradient boosting on the log change, one quantile regression per quantile level.

    Pooled across all series and horizons, with lag, growth and season-timing features.
    `exclude_recent_weeks` (used by `lightgbm_v2`) leaves out training rows whose target week
    is among the newest weeks, because UKHSA later revises those values upwards.
    """

    def __init__(self, cfg: dict, name: str = "lightgbm", exclude_recent_weeks: int = 0):
        self.cfg = cfg
        self.name = name
        self.exclude_recent_weeks = exclude_recent_weeks
        self.models: dict[float, lgb.Booster] = {}

    def fit(self, target: pd.DataFrame, cutoff: pd.Timestamp) -> None:
        fc = self.cfg["forecast"]
        frame = make_frame(target[target["week"] <= cutoff], fc["horizons"], self.cfg)
        train = training_rows(frame, self.cfg)
        if self.exclude_recent_weeks:
            train = train[train["target_week"] <= cutoff - pd.Timedelta(weeks=self.exclude_recent_weeks)]
        if len(train) < MIN_TRAINING_ROWS:
            raise ValueError(f"only {len(train)} training rows before {cutoff.date()}")
        params = dict(self.cfg["lightgbm"])
        rounds = params.pop("num_boost_round")
        data = lgb.Dataset(train[FEATURES], train["y"], categorical_feature=["series"], free_raw_data=False)
        for q in fc["quantiles"]:
            p = params | {"objective": "quantile", "alpha": q, "seed": fc["seed"], "verbose": -1}
            self.models[q] = lgb.train(p, data, num_boost_round=rounds)

    def predict(self, target: pd.DataFrame, origin: pd.Timestamp, horizons: list[int]) -> pd.DataFrame:
        fc = self.cfg["forecast"]
        off, qs = fc["log_offset"], fc["quantiles"]
        frame = make_frame(target[target["week"] <= origin], horizons, self.cfg)
        x = frame[frame["week"] == origin].dropna(subset=NUMERIC_FEATURES)
        if x.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        preds = np.column_stack([self.models[q].predict(x[FEATURES]) for q in qs])
        # Quantile regressions are fitted separately and can cross; sorting fixes that.
        preds = np.sort(preds, axis=1)
        values = np.clip(np.exp(x["ly0"].to_numpy()[:, None] + preds) - off, 0, None)
        rows = []
        for (sid, h), vals in zip(x[["series_id", "horizon"]].itertuples(index=False), values, strict=True):
            rows += _rows(sid, origin, int(h), qs, vals)
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def all_models(cfg: dict) -> list[NaiveModel | SeasonalModel | LightGBMModel]:
    return [
        NaiveModel(cfg),
        SeasonalModel(cfg),
        LightGBMModel(cfg),
        LightGBMModel(cfg, name="lightgbm_v2", exclude_recent_weeks=cfg["lightgbm_v2"]["exclude_recent_label_weeks"]),
    ]
