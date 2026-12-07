"""Simple benchmark forecasts (Hyndman & Athanasopoulos, ch. 5).

Every function takes the history available at the forecast origin and
returns ``horizon`` future values as a NumPy array. ``rolling_benchmarks``
applies them at every daily origin of the test period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as cfg


def mean_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Average of all past observations."""
    return np.full(horizon, np.mean(history))


def naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Last observed value carried forward."""
    return np.full(horizon, history[-1])


def seasonal_naive_forecast(history: np.ndarray, horizon: int,
                            season: int) -> np.ndarray:
    """Value from the same point in the previous season.

    season = 24 -> same hour yesterday; season = 168 -> same hour last week.
    For horizon > season the last season is repeated.
    """
    last_season = history[-season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last_season, reps)[:horizon]


def drift_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Straight line from the first to the last observation, extrapolated."""
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return history[-1] + slope * np.arange(1, horizon + 1)


BENCHMARKS = {
    "mean": mean_forecast,
    "naive": naive_forecast,
    "seasonal_naive_daily":
        lambda h, n: seasonal_naive_forecast(h, n, cfg.DAILY_PERIOD),
    "seasonal_naive_weekly":
        lambda h, n: seasonal_naive_forecast(h, n, cfg.WEEKLY_PERIOD),
    "drift": drift_forecast,
}


def rolling_benchmarks(y_train: pd.Series, y_test: pd.Series,
                       horizon: int = cfg.HORIZON) -> pd.DataFrame:
    """24 h benchmark forecasts from each daily origin in the test period.

    At origin k the history is the training data plus the first k days of the
    test period, i.e. exactly what would have been observed by then.
    """
    full = pd.concat([y_train, y_test]).to_numpy()
    n_train = len(y_train)
    out = {name: np.empty(len(y_test)) for name in BENCHMARKS}
    for start in range(0, len(y_test), horizon):
        history = full[:n_train + start]
        steps = min(horizon, len(y_test) - start)
        for name, func in BENCHMARKS.items():
            out[name][start:start + steps] = func(history, steps)
    return pd.DataFrame(out, index=y_test.index)
