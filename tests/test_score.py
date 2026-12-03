import numpy as np
import pandas as pd
import pytest

from flucast.score import score_forecasts, summarise

QS = [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]


def _forecast(values, model="m", series="England|all"):
    return pd.DataFrame(
        {
            "model": model,
            "forecast_date": "2026-12-03",
            "series_id": series,
            "horizon": 1,
            "target_week": pd.Timestamp("2026-11-30"),
            "quantile": QS,
            "value": values,
        }
    )


def _truth(y):
    return pd.DataFrame({"series_id": ["England|all"], "week": [pd.Timestamp("2026-11-30")], "value": [y]})


def interval_wis(values: dict[float, float], y: float) -> float:
    """WIS from the interval definition (Bracher et al. 2021), for checking."""
    alphas = [0.05, 0.1, 0.2, 0.5]
    total = 0.5 * abs(y - values[0.5])
    for a in alphas:
        lo, hi = values[a / 2], values[1 - a / 2]
        interval = (hi - lo) + (2 / a) * max(lo - y, 0) + (2 / a) * max(y - hi, 0)
        total += (a / 2) * interval
    return total / (len(alphas) + 0.5)


@pytest.mark.parametrize("y", [0.0, 3.0, 5.2, 9.0, 40.0])
def test_wis_matches_interval_definition(y):
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    s = score_forecasts(_forecast(values), _truth(y))
    assert s["wis"].iloc[0] == pytest.approx(interval_wis(dict(zip(QS, values, strict=True)), y))


def test_perfect_point_forecast_scores_zero():
    s = score_forecasts(_forecast([5.0] * 9), _truth(5.0))
    assert s["wis"].iloc[0] == 0
    assert s["cover_50"].iloc[0] and s["cover_90"].iloc[0]


def test_coverage_flags():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    s = score_forecasts(_forecast(values), _truth(7.5))
    assert not s["cover_50"].iloc[0]
    assert s["cover_90"].iloc[0]


def test_unscorable_forecasts_are_dropped():
    s = score_forecasts(_forecast([1] * 9), _truth(1.0).assign(week=pd.Timestamp("2020-01-06")))
    assert s.empty


def test_relative_wis_against_baseline():
    f = pd.concat([_forecast(np.arange(1, 10), model="naive"), _forecast(np.full(9, 5.0), model="good")])
    s = score_forecasts(f, _truth(5.0))
    out = summarise(s, ["model"]).set_index("model")
    assert out.loc["naive", "rel_wis"] == pytest.approx(1.0)
    assert out.loc["good", "rel_wis"] == 0
