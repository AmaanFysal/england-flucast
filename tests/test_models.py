import numpy as np
import pandas as pd
import pytest

from flucast.features import make_frame
from flucast.models import LightGBMModel, NaiveModel, SeasonalModel

ORIGIN = pd.Timestamp("2025-12-01")


def lightgbm_v2(cfg):
    return LightGBMModel(cfg, name="lightgbm_v2", exclude_recent_weeks=2)


MODELS = [NaiveModel, SeasonalModel, LightGBMModel, lightgbm_v2]


def test_labels_align_with_future_values(cfg, synthetic_target):
    frame = make_frame(synthetic_target, [1, 3], cfg)
    off = cfg["forecast"]["log_offset"]
    s = synthetic_target[synthetic_target["series_id"] == "London|all"].set_index("week")["value"]
    for h in [1, 3]:
        row = frame[(frame["series_id"] == "London|all") & (frame["week"] == ORIGIN) & (frame["horizon"] == h)]
        expected = np.log(s[ORIGIN + pd.Timedelta(weeks=h)] + off) - np.log(s[ORIGIN] + off)
        assert row["y"].iloc[0] == pytest.approx(expected)
        assert row["d1"].iloc[0] == pytest.approx(
            np.log(s[ORIGIN] + off) - np.log(s[ORIGIN - pd.Timedelta(weeks=1)] + off)
        )


@pytest.mark.parametrize("model_cls", MODELS)
def test_models_ignore_data_after_origin(cfg, synthetic_target, model_cls):
    """Changing values after the origin must not change the forecast."""
    altered = synthetic_target.copy()
    future = altered["week"] > ORIGIN
    altered.loc[future, "value"] = altered.loc[future, "value"] * 100

    outputs = []
    for target in [synthetic_target, altered]:
        m = model_cls(cfg)
        m.fit(target, ORIGIN)
        outputs.append(m.predict(target, ORIGIN, [1, 2, 3, 4]))
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


@pytest.mark.parametrize("model_cls", MODELS)
def test_quantiles_are_ordered_and_non_negative(cfg, synthetic_target, model_cls):
    m = model_cls(cfg)
    m.fit(synthetic_target, ORIGIN)
    out = m.predict(synthetic_target, ORIGIN, [1, 2, 3, 4])
    assert len(out) == 18 * 4 * len(cfg["forecast"]["quantiles"])
    assert (out["value"] >= 0).all()
    for _, g in out.groupby(["series_id", "horizon"]):
        assert g.sort_values("quantile")["value"].is_monotonic_increasing


def test_naive_median_is_last_value(cfg, synthetic_target):
    out = NaiveModel(cfg).predict(synthetic_target, ORIGIN, [1, 4])
    last = synthetic_target[synthetic_target["week"] == ORIGIN].set_index("series_id")["value"]
    med = out[out["quantile"] == 0.5]
    assert np.allclose(med["value"].to_numpy(), last.loc[med["series_id"]].to_numpy())


def test_series_missing_origin_week_is_skipped(cfg, synthetic_target):
    t = synthetic_target[~((synthetic_target["series_id"] == "London|all") & (synthetic_target["week"] == ORIGIN))]
    out = NaiveModel(cfg).predict(t, ORIGIN, [1])
    assert "London|all" not in set(out["series_id"])


def test_v2_does_not_train_on_newest_two_weeks(cfg, synthetic_target):
    """Changing the two newest weeks changes lightgbm's fitted trees but not lightgbm_v2's."""
    altered = synthetic_target.copy()
    newest = altered["week"].between(ORIGIN - pd.Timedelta(weeks=1), ORIGIN)
    altered.loc[newest, "value"] *= 3

    def trees(model, target):
        model.fit(target, ORIGIN)
        return model.models[0.5].model_to_string()

    assert trees(lightgbm_v2(cfg), synthetic_target) == trees(lightgbm_v2(cfg), altered)
    assert trees(LightGBMModel(cfg), synthetic_target) != trees(LightGBMModel(cfg), altered)
