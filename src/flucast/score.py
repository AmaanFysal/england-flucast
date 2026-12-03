"""Proper scoring for quantile forecasts.

WIS (weighted interval score) is computed from the pinball loss:
    WIS = (2 / n_quantiles) * sum over quantiles of pinball_loss
which equals the interval-based definition of Bracher et al. (2021) when the
quantile set is symmetric and includes the median. Lower is better.
"""

import numpy as np
import pandas as pd

# A live round is identified by its newest data week (origin_week) and forecast date.
# Backtests have only forecast_date, which equals the origin.
KEY = ["model", "forecast_date", "origin_week", "series_id", "horizon", "target_week"]
SCORE_COLUMNS = ["observed", "wis", "log_wis", "ae_median", "cover_50", "cover_90"]


def pinball(q: np.ndarray, value: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(y < value, 1 - q, q) * np.abs(y - value)


def score_forecasts(forecasts: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Score each forecast against `truth` (series_id, week, value). Unobserved targets are dropped.

    Returns WIS on the natural and log(x + 1) scales, absolute error of the median
    and whether the 50% and 90% intervals contained the observed value.
    """
    keys = [k for k in KEY if k in forecasts.columns]
    t = truth.rename(columns={"week": "target_week", "value": "observed"})[["series_id", "target_week", "observed"]]
    df = forecasts.merge(t, on=["series_id", "target_week"])
    if df.empty:
        return pd.DataFrame(columns=keys + SCORE_COLUMNS)

    q, v, y = df["quantile"].to_numpy(), df["value"].to_numpy(), df["observed"].to_numpy()
    df["pl"] = 2 * pinball(q, v, y)
    df["pl_log"] = 2 * pinball(q, np.log1p(v), np.log1p(y))
    out = df.groupby(keys).agg(observed=("observed", "first"), wis=("pl", "mean"), log_wis=("pl_log", "mean"))

    by_q = df.set_index(keys + ["quantile"])["value"].unstack()
    out["ae_median"] = (out["observed"] - by_q[0.5]).abs()
    out["cover_50"] = out["observed"].between(by_q[0.25], by_q[0.75])
    out["cover_90"] = out["observed"].between(by_q[0.05], by_q[0.95])
    return out.reset_index()


def summarise(scores: pd.DataFrame, by: list[str], baseline: str = "naive") -> pd.DataFrame:
    """Mean scores per group, with WIS relative to the baseline on matched forecasts.

    Only forecasts the baseline also made are included, so every model is compared on
    identical targets. Relative WIS below 1 means better than the baseline.
    """
    match = [k for k in KEY if k != "model" and k in scores.columns]
    base = scores.loc[scores["model"] == baseline, match + ["wis", "log_wis"]]
    m = scores.merge(base, on=match, suffixes=("", "_base"))
    g = m.groupby(by)
    out = g.agg(
        n=("wis", "size"),
        wis=("wis", "mean"),
        log_wis=("log_wis", "mean"),
        ae_median=("ae_median", "mean"),
        cover_50=("cover_50", "mean"),
        cover_90=("cover_90", "mean"),
    )
    out.insert(2, "rel_wis", g["wis"].sum() / g["wis_base"].sum())
    out.insert(4, "rel_log_wis", g["log_wis"].sum() / g["log_wis_base"].sum())
    return out.reset_index()
