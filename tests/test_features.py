"""Leakage tests: no feature may use target values from the forecast day."""

import numpy as np
import pandas as pd

from household_power import config as cfg
from household_power import features as F


def _toy_hourly(days=30):
    idx = pd.date_range("2010-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.random(len(idx)) for c in
                       [cfg.TARGET] + cfg.MEASURED_COLS + cfg.SUBMETER_COLS
                       + ["Sub_metering_rest"]}, index=idx)
    return df


def test_lag_features_use_only_past_values():
    df = F.add_lag_features(_toy_hourly())
    assert df["lag_24"].iloc[48] == df[cfg.TARGET].iloc[24]
    assert df["lag_168"].iloc[200] == df[cfg.TARGET].iloc[32]


def test_genuine_features_unchanged_when_forecast_day_is_altered():
    """Changing every target value on the last day must not change any
    genuine (non-conditional) feature on that day."""
    base = _toy_hourly()
    altered = base.copy()
    altered.loc[altered.index[-24:], cfg.TARGET] = 999.0
    altered.loc[altered.index[-24:], cfg.MEASURED_COLS] = 999.0
    cols = F.columns_for("all_genuine")
    a = F.make_feature_table(base)[cols].iloc[-24:]
    b = F.make_feature_table(altered)[cols].iloc[-24:]
    pd.testing.assert_frame_equal(a, b)


def test_conditional_features_do_see_the_forecast_day():
    base = _toy_hourly()
    altered = base.copy()
    altered.loc[altered.index[-24:], cfg.MEASURED_COLS] = 999.0
    col = "Global_intensity_current"
    assert (F.make_feature_table(altered)[col].iloc[-24:] == 999.0).all()


def test_previous_day_features_refer_to_previous_calendar_day():
    df = F.add_previous_day_features(_toy_hourly())
    day2 = df.loc["2010-01-02"]
    day1_target = df.loc["2010-01-01", cfg.TARGET]
    assert np.allclose(day2["gap_prev_day_mean"], day1_target.mean())
    assert np.allclose(day2["gap_prev_day_last"], day1_target.iloc[-1])
