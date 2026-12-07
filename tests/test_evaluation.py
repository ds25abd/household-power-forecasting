import numpy as np
import pandas as pd

from household_power import evaluation as ev


def test_metrics_zero_for_perfect_forecast():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    train = np.random.default_rng(0).random(100)
    assert ev.mae(y, y) == 0
    assert ev.rmse(y, y) == 0
    assert ev.bias(y, y) == 0
    assert ev.mase(y, y, train) == 0


def test_mase_equals_one_for_in_sample_seasonal_naive_error():
    rng = np.random.default_rng(1)
    train = rng.random(24 * 10)
    scale = ev.mase_scale(train)
    y = np.zeros(24)
    f = np.full(24, scale)
    assert np.isclose(ev.mase(y, f, train), 1.0)


def test_bias_sign():
    assert ev.bias([1, 1], [2, 2]) == 1.0      # over-forecast is positive


def test_interval_coverage():
    s = ev.interval_scores([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 4, 6])
    assert s["coverage"] == 0.75


def test_diebold_mariano_detects_better_forecast():
    rng = np.random.default_rng(2)
    y = rng.normal(size=500)
    good = y + rng.normal(scale=0.1, size=500)
    bad = y + rng.normal(scale=1.0, size=500)
    stat, p = ev.diebold_mariano(y, good, bad, horizon=1)
    assert stat < 0 and p < 0.01


def test_error_by_horizon_shape():
    idx = pd.date_range("2010-01-01", periods=48, freq="h")
    fc = pd.DataFrame({"actual": 1.0, "m": 2.0}, index=idx)
    out = ev.error_by_horizon(fc)
    assert out.shape == (24, 1) and (out["m"] == 1.0).all()
