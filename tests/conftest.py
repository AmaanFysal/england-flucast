import numpy as np
import pandas as pd
import pytest

from flucast.config import load_config
from flucast.features import series_categories


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def synthetic_target(cfg):
    """Every target series with a winter peak each year, weekly from 2015 to mid-2026."""
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2015-06-29", "2026-06-29", freq="7D")
    frames = []
    for i, sid in enumerate(series_categories(cfg)):
        geo, age = sid.split("|")
        peak_week = 24 + (i % 5)
        sw = ((weeks - pd.Timestamp("2015-06-29")).days // 7) % 52
        value = (1 + i % 3) * 10 * np.exp(-0.5 * ((sw - peak_week) / 4) ** 2) + 0.3
        value = value * rng.lognormal(0, 0.1, len(weeks))
        frames.append(pd.DataFrame({"series_id": sid, "geography": geo, "age": age, "week": weeks, "value": value}))
    return pd.concat(frames, ignore_index=True)
