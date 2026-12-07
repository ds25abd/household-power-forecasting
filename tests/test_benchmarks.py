import numpy as np
import pandas as pd

from household_power import config as cfg
from household_power.models import benchmarks as bm


def _series(n):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    return pd.Series(np.arange(n, dtype=float), index=idx)


def test_forecast_lengths_match_test_period():
    y = _series(24 * 30)
    train, test = y.iloc[:-cfg.TEST_STEPS], y.iloc[-cfg.TEST_STEPS:]
    fc = bm.rolling_benchmarks(train, test)
    assert len(fc) == len(test)
    assert fc.index.equals(test.index)
    assert not fc.isna().any().any()


def test_seasonal_naive_repeats_last_season():
    h = np.arange(48, dtype=float)
    assert np.array_equal(bm.seasonal_naive_forecast(h, 24, 24), h[-24:])


def test_rolling_benchmarks_use_only_data_before_origin():
    """At the second origin the daily seasonal naive equals the first test day."""
    y = _series(24 * 20)
    train, test = y.iloc[:-48], y.iloc[-48:]
    fc = bm.rolling_benchmarks(train, test)
    assert np.array_equal(fc["seasonal_naive_daily"].iloc[24:].values,
                          test.iloc[:24].values)
    assert np.array_equal(fc["seasonal_naive_daily"].iloc[:24].values,
                          train.iloc[-24:].values)


def test_drift_on_linear_series_is_exact():
    h = np.arange(100, dtype=float)
    assert np.allclose(bm.drift_forecast(h, 5), np.arange(100, 105))
