"""Proper scoring for quantile forecasts.

WIS (weighted interval score) is computed from the pinball loss:
    WIS = (2 / n_quantiles) * sum over quantiles of pinball_loss
which equals the interval-based definition of Bracher et al. (2021) when the
quantile set is symmetric and includes the median. Lower is better.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A forecast round is identified by its newest data week (origin_week); live rounds
# also carry forecast_date. Backtests have only forecast_date (equal to the origin).
KEY = ["model", "forecast_date", "origin_week", "series_id", "horizon", "target_week"]


def pinball(q: np.ndarray, value: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(y < value, 1 - q, q) * np.abs(y - value)


def score_forecasts(forecasts: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Score each forecast (one row per key) against `truth` (series_id, week, value).

    Returns WIS on the natural and log(x + 1) scales, absolute error of the median
    and whether the 50% and 90% intervals contained the observed value.
    """
    t = truth.rename(columns={"week": "target_week", "value": "observed"})[["series_id", "target_week", "observed"]]
    df = forecasts.merge(t, on=["series_id", "target_week"], how="inner")
    if df.empty:
        return pd.DataFrame(columns=KEY + ["observed", "wis", "log_wis", "ae_median", "cover_50", "cover_90"])
    q, v, y = df["quantile"].to_numpy(), df["value"].to_numpy(), df["observed"].to_numpy()
    df["pl"] = pinball(q, v, y)
    df["pl_log"] = pinball(q, np.log1p(v), np.log1p(y))

    def per_forecast(g: pd.DataFrame) -> pd.Series:
        by_q = g.set_index("quantile")["value"]
        obs = g["observed"].iloc[0]
        n = len(g)
        return pd.Series(
            {
                "observed": obs,
                "wis": 2 * g["pl"].sum() / n,
                "log_wis": 2 * g["pl_log"].sum() / n,
                "ae_median": abs(obs - by_q[0.5]),
                "cover_50": by_q[0.25] <= obs <= by_q[0.75],
                "cover_90": by_q[0.05] <= obs <= by_q[0.95],
            }
        )

    keys = [k for k in KEY if k in df.columns]
    return df.groupby(keys, observed=True).apply(per_forecast, include_groups=False).reset_index()


def summarise(scores: pd.DataFrame, by: list[str], baseline: str = "naive") -> pd.DataFrame:
    """Mean scores per group, with WIS relative to the baseline on matched forecasts.

    Relative WIS only uses (series, origin, horizon) cases that the baseline also forecast,
    so models are compared on identical targets. Below 1 means better than the baseline.
    """
    match = [k for k in KEY if k != "model" and k in scores.columns]
    base = scores[scores["model"] == baseline][match + ["wis", "log_wis"]].rename(
        columns={"wis": "base_wis", "log_wis": "base_log_wis"}
    )
    m = scores.merge(base, on=match, how="inner")
    out = m.groupby(by).agg(
        n=("wis", "size"),
        wis=("wis", "mean"),
        rel_wis=("wis", "sum"),
        base_wis=("base_wis", "sum"),
        log_wis=("log_wis", "mean"),
        rel_log_wis=("log_wis", "sum"),
        base_log_wis=("base_log_wis", "sum"),
        ae_median=("ae_median", "mean"),
        cover_50=("cover_50", "mean"),
        cover_90=("cover_90", "mean"),
    )
    out["rel_wis"] = out["rel_wis"] / out["base_wis"]
    out["rel_log_wis"] = out["rel_log_wis"] / out["base_log_wis"]
    return out.drop(columns=["base_wis", "base_log_wis"]).reset_index()
