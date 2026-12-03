"""End to end: two weekly releases through snapshot, forecast and scoring, with a fake API."""

import copy
import json
from datetime import UTC, datetime
from urllib.parse import unquote

import httpx
import pandas as pd
import pytest

from flucast.fetch import take_snapshot
from flucast.pipeline import load_forecasts, run_forecast, run_scoring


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


@pytest.fixture
def tmp_cfg(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["snapshot"]["raw_dir"] = str(tmp_path / "raw")
    c["forecast"]["forecast_dir"] = str(tmp_path / "forecasts")
    c["score"]["scores_dir"] = str(tmp_path / "scores")
    c["score"]["track_record"] = str(tmp_path / "TRACK_RECORD.md")
    return c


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
    assert run_forecast(tmp_cfg, today=datetime(2026, 12, 3, 11, tzinfo=UTC)) is None  # same data week

    r = take_snapshot(tmp_cfg, client=fake_api(release2), now=datetime(2026, 12, 3, 15, tzinfo=UTC))
    assert r.is_new
    run_forecast(tmp_cfg, today=datetime(2026, 12, 3, 15, tzinfo=UTC))

    forecasts = load_forecasts(tmp_cfg)
    assert set(forecasts["origin_week"].dt.strftime("%Y-%m-%d")) == {"2026-11-16", "2026-11-23"}
    assert set(forecasts["model"]) == {"naive", "seasonal", "lightgbm"}
    assert (forecasts["model_version"] == tmp_cfg["forecast"]["model_version"]).all()

    text = run_scoring(tmp_cfg)
    first = pd.read_csv(tmp_path / "scores" / "scores_first_published.csv")
    # Only the first round's 1-week-ahead forecasts (target week 2026-11-23) can be scored yet.
    assert set(first["horizon"]) == {1}
    assert set(first["target_week"]) == {"2026-11-23"}
    assert len(first) == 3 * 18
    assert "Forecast rounds so far: **2**" in text
    # Both rounds share a forecast date but are stored and scored separately.
    files = sorted(p.name for p in (tmp_path / "forecasts").glob("*.csv"))
    assert files == ["2026-12-03_data-2026-11-16.csv", "2026-12-03_data-2026-11-23.csv"]
    assert first["origin_week"].nunique() == 1
