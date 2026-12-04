"""End to end: two weekly releases through snapshot, forecast and scoring, with a fake API."""

import json
from datetime import UTC, datetime
from urllib.parse import unquote

import httpx
import pandas as pd

from flucast.features import complete_weeks, series_categories
from flucast.fetch import take_snapshot
from flucast.pipeline import SCORE_DECIMALS, load_forecasts, run_forecast, run_scoring
from flucast.plot import plot_round
from flucast.report import forecast_report


def fake_api(target: pd.DataFrame) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        parts = request.url.path.split("/")
        geo, metric = unquote(parts[-3]), parts[-1]
        rows = target[target["geography"] == geo]
        results = [
            {
                "geography_type": "Nation" if geo == "England" else "UKHSA Region",
                "geography": geo,
                "metric": metric,
                "stratum": "default",
                "sex": "all",
                "age": r.age,
                "date": r.week.strftime("%Y-%m-%d"),
                "metric_value": round(r.value, 2),
                "in_reporting_delay_period": False,
            }
            for r in rows.itertuples()
        ]
        body = {"count": len(results), "next": None, "previous": None, "results": results}
        return httpx.Response(200, content=json.dumps(body).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_two_weekly_rounds(tmp_cfg, synthetic_target, tmp_path):
    # Extend the synthetic data to this season.
    weeks = pd.date_range("2026-07-06", "2026-11-23", freq="7D")
    extra = []
    for sid, g in synthetic_target.groupby("series_id"):
        last = g.iloc[-1]
        extra.append(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "geography": last["geography"],
                    "age": last["age"],
                    "week": weeks,
                    "value": [1.0 + 0.5 * i for i in range(len(weeks))],
                }
            )
        )
    full = pd.concat([synthetic_target, *extra], ignore_index=True)
    release1 = full[full["week"] <= "2026-11-16"]
    release2 = full.copy()
    release2.loc[release2["week"] == "2026-11-16", "value"] += 0.4  # a revision

    take_snapshot(tmp_cfg, client=fake_api(release1), now=datetime(2026, 12, 3, 10, tzinfo=UTC))
    run_forecast(tmp_cfg, today=datetime(2026, 12, 3, 10, tzinfo=UTC))
    run_forecast(tmp_cfg, today=datetime(2026, 12, 3, 11, tzinfo=UTC))  # same data week: skipped
    assert len(list((tmp_path / "forecasts").glob("*.csv"))) == 1

    r = take_snapshot(tmp_cfg, client=fake_api(release2), now=datetime(2026, 12, 3, 15, tzinfo=UTC))
    assert r.is_new
    run_forecast(tmp_cfg, today=datetime(2026, 12, 3, 15, tzinfo=UTC))

    forecasts = load_forecasts(tmp_cfg)
    assert set(forecasts["origin_week"].dt.strftime("%Y-%m-%d")) == {"2026-11-16", "2026-11-23"}
    assert set(forecasts["model"]) == {"naive", "seasonal", "lightgbm", "lightgbm_v2"}
    assert (forecasts["model_version"] == tmp_cfg["forecast"]["model_version"]).all()

    text = run_scoring(tmp_cfg)
    first = pd.read_csv(tmp_path / "scores" / "scores_first_published.csv")
    # Only the first round's 1-week-ahead forecasts (target week 2026-11-23) are scorable.
    assert set(first["horizon"]) == {1}
    assert set(first["target_week"]) == {"2026-11-23"}
    assert len(first) == 4 * 18
    floats = first.select_dtypes("float")
    assert (floats == floats.round(SCORE_DECIMALS)).all().all()
    assert "Forecast rounds: **2**" in text
    # Both rounds share a forecast date but are stored and scored separately.
    files = sorted(p.name for p in (tmp_path / "forecasts").glob("*.csv"))
    assert files == ["2026-12-03_data-2026-11-16.csv", "2026-12-03_data-2026-11-23.csv"]
    assert first["origin_week"].nunique() == 1


def test_region_behind_is_skipped_not_fatal(tmp_cfg, synthetic_target, tmp_path):
    # London has not reported the newest week; the other 17 series are still forecast.
    release = synthetic_target[
        ~((synthetic_target["series_id"] == "London|all") & (synthetic_target["week"] == "2026-06-29"))
    ]
    take_snapshot(tmp_cfg, client=fake_api(release), now=datetime(2026, 7, 2, 10, tzinfo=UTC))
    run_forecast(tmp_cfg, today=datetime(2026, 7, 2, 10, tzinfo=UTC))

    forecasts = load_forecasts(tmp_cfg)
    assert forecasts["series_id"].nunique() == 17
    assert "London|all" not in set(forecasts["series_id"])

    # The chart still draws all 18 panels.
    latest = forecasts[forecasts["model"] == "lightgbm"]
    plot_round(complete_weeks(release), latest, series_categories(tmp_cfg), tmp_path / "chart.png")
    assert (tmp_path / "chart.png").exists()

    # The written report lists London as not forecast and converts rates to admissions.
    text = forecast_report(release, latest, tmp_cfg)
    assert "| London | no data | not forecast this week |" in text
    assert "| 1 week ahead |" in text
