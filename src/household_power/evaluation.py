"""Forecast accuracy metrics, interval coverage and Diebold-Mariano tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def bias(y, f) -> float:
    """Mean of forecast - actual: positive means over-forecasting."""
    return float(np.mean(np.asarray(f) - np.asarray(y)))


def mase_scale(y_train, season: int = cfg.DAILY_PERIOD) -> float:
    """In-sample MAE of the seasonal naive method (denominator of MASE)."""
    y_train = np.asarray(y_train, dtype=float)
    return float(np.mean(np.abs(y_train[season:] - y_train[:-season])))


def mase(y, f, y_train, season: int = cfg.DAILY_PERIOD) -> float:
    """Mean absolute scaled error (Hyndman & Koehler, 2006).

    MASE < 1 means the forecast beats the in-sample daily seasonal naive.
    """
    return mae(y, f) / mase_scale(y_train, season)


def interval_scores(y, lower, upper) -> dict:
    """Empirical coverage and mean width of a prediction interval."""
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return {"coverage": float(np.mean((y >= lower) & (y <= upper))),
            "mean_width": float(np.mean(upper - lower))}


def evaluate_forecasts(forecasts: pd.DataFrame, y_train: pd.Series,
                       actual_col: str = "actual") -> pd.DataFrame:
    """Compute MAE, RMSE, MASE and Bias for every forecast column."""
    y = forecasts[actual_col]
    rows = []
    for col in forecasts.columns.drop(actual_col):
        f = forecasts[col]
        rows.append({"model": col, "MAE": mae(y, f), "RMSE": rmse(y, f),
                     "MASE": mase(y, f, y_train), "Bias": bias(y, f)})
    return pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)


def error_by_horizon(forecasts: pd.DataFrame, horizon: int = cfg.HORIZON,
                     actual_col: str = "actual") -> pd.DataFrame:
    """MAE as a function of steps ahead (1..horizon) from each origin."""
    step = (np.arange(len(forecasts)) % horizon) + 1
    abs_err = forecasts.drop(columns=actual_col).sub(
        forecasts[actual_col], axis=0).abs()
    return abs_err.groupby(step).mean().rename_axis("steps_ahead")


def diebold_mariano(y, f1, f2, horizon: int = cfg.HORIZON,
                    power: int = 2) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey et al. (1997) small-sample fix.

    H0: forecasts 1 and 2 are equally accurate. A negative statistic means
    forecast 1 has the lower loss. The long-run variance allows for
    autocorrelation up to lag horizon - 1, as expected for multi-step errors.
    """
    y, f1, f2 = map(np.asarray, (y, f1, f2))
    d = np.abs(y - f1) ** power - np.abs(y - f2) ** power
    n = len(d)
    d_mean = d.mean()
    gamma = [np.mean((d[k:] - d_mean) * (d[:n - k] - d_mean))
             for k in range(horizon)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:                       # fall back to the lag-0 variance
        var = gamma[0] / n
    dm = d_mean / np.sqrt(var)
    correction = np.sqrt((n + 1 - 2 * horizon
                          + horizon * (horizon - 1) / n) / n)
    dm_hln = dm * correction
    p_value = 2 * stats.t.sf(np.abs(dm_hln), df=n - 1)
    return float(dm_hln), float(p_value)


def dm_against_reference(forecasts: pd.DataFrame, reference: str,
                         actual_col: str = "actual") -> pd.DataFrame:
    """DM test of every model against a reference (e.g. best benchmark)."""
    y = forecasts[actual_col]
    rows = []
    for col in forecasts.columns.drop([actual_col, reference]):
        stat, p = diebold_mariano(y, forecasts[col], forecasts[reference])
        rows.append({"model": col, "reference": reference,
                     "DM_stat": stat, "p_value": p})
    return pd.DataFrame(rows)
