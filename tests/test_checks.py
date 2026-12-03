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
    check_target(synthetic_target, datetime(2026, 7, 2), cfg)


def test_target_checks_catch_problems(cfg, synthetic_target):
    t = synthetic_target[synthetic_target["series_id"] != "London|all"]
    t = t[t["week"] != pd.Timestamp("2026-06-01")]
    with pytest.raises(DataCheckError) as e:
        check_target(t, datetime(2026, 9, 1), cfg)
    text = str(e.value)
    assert "missing series" in text
    assert "days old" in text
    assert "gap" in text
