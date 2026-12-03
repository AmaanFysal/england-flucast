from datetime import datetime

import pandas as pd
import pytest

from flucast.checks import DataCheckError, check_raw, check_target


def _raw(**overrides):
    row = {
        "snapshot_id": "s",
        "geography_type": "Nation",
        "geography": "England",
        "metric": "influenza_healthcare_hospitalAdmissionRateByWeek",
        "age": "all",
        "sex": "all",
        "stratum": "default",
        "week": pd.Timestamp("2026-11-16"),
        "value": 1.0,
        "in_reporting_delay_period": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_clean_raw_passes(cfg):
    check_raw(_raw(), cfg)


def test_duplicate_fails(cfg):
    with pytest.raises(DataCheckError, match="duplicate"):
        check_raw(pd.concat([_raw(), _raw(value=2.0)]), cfg)


def test_allowed_duplicate_passes(cfg):
    dupe = _raw(metric="influenza_healthcare_ICUHDUadmissionRateByWeek", week=pd.Timestamp("2018-01-01"))
    check_raw(pd.concat([dupe, dupe.assign(value=2.0)]), cfg)


def test_bad_values_fail(cfg):
    with pytest.raises(DataCheckError) as e:
        check_raw(pd.concat([_raw(value=-1.0), _raw(week=pd.Timestamp("2026-11-17"))]), cfg)
    assert len(e.value.problems) == 2


def test_target_checks_pass_on_complete_data(cfg, synthetic_target):
    assert check_target(synthetic_target, datetime(2026, 7, 2), cfg) == {}


def test_series_problems_skip_only_that_series(cfg, synthetic_target):
    t = synthetic_target[synthetic_target["series_id"] != "London|all"]
    t = t[~((t["series_id"] == "North East|all") & (t["week"] == pd.Timestamp("2026-06-01")))]
    t = t[~((t["series_id"] == "South West|all") & (t["week"] == pd.Timestamp("2026-06-29")))]
    skipped = check_target(t, datetime(2026, 7, 2), cfg)
    assert set(skipped) == {"London|all", "North East|all", "South West|all"}
    assert "missing" in skipped["London|all"]
    assert "gap" in skipped["North East|all"]
    assert "latest week" in skipped["South West|all"]


def test_too_many_series_problems_fail(cfg, synthetic_target):
    regions = ["London|all", "North East|all", "North West|all", "South East|all"]
    t = synthetic_target[~synthetic_target["series_id"].isin(regions)]
    with pytest.raises(DataCheckError, match="4 series have problems"):
        check_target(t, datetime(2026, 7, 2), cfg)


def test_stale_release_fails(cfg, synthetic_target):
    with pytest.raises(DataCheckError, match="days old"):
        check_target(synthetic_target, datetime(2026, 9, 1), cfg)
