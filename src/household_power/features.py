"""Feature engineering for the feature-based (XGBoost) model.

All forecasts are made at midnight for the following 24 hours. A feature is
therefore only allowed if its value is known at the forecast origin:

* calendar features are known for any future time;
* target lags must be >= 24 hours (lag 24 at 23:00 is 23:00 yesterday, which
  is the last observation before the origin);
* "previous day" summaries describe the day before the target's day;
* measured variables are used either lagged by 24 h (genuine forecast) or at
  the same hour (``measured_current`` - a conditional forecast that uses
  information not available at the origin; kept only for comparison).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg

TARGET_LAGS = [24, 25, 26, 48, 72, 168, 336]
ROLL_WINDOWS = [24, 72, 168]
LAGGED_MEASURED = cfg.MEASURED_COLS + cfg.SUBMETER_COLS + ["Sub_metering_rest"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features, with sine/cosine encodings for the cycles."""
    out = df.copy()
    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.dayofweek
    out["month"] = out.index.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


def add_lag_features(df: pd.DataFrame, col: str = cfg.TARGET,
                     lags=TARGET_LAGS) -> pd.DataFrame:
    """Lagged target values (all >= 24 h, so known at the origin)."""
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[col].shift(lag)
    # Mean of the same hour over the previous 7 days.
    out["same_hour_week_mean"] = np.mean(
        [out[col].shift(24 * k) for k in range(1, 8)], axis=0)
    return out


def _previous_day_stats(series: pd.Series, prefix: str,
                        stats=("mean", "max", "min", "last")) -> pd.DataFrame:
    """Daily statistics of the *previous* calendar day, broadcast to hours."""
    daily = series.resample("D").agg(list(stats)).shift(1)
    daily.columns = [f"{prefix}_prev_day_{s}" for s in stats]
    return daily.reindex(series.index.normalize()).set_axis(series.index)


def add_previous_day_features(df: pd.DataFrame,
                              col: str = cfg.TARGET) -> pd.DataFrame:
    """Summaries of yesterday's demand (level, peak, base load, last value)."""
    return df.join(_previous_day_stats(df[col], "gap"))


def add_rolling_features(df: pd.DataFrame, col: str = cfg.TARGET,
                         windows=ROLL_WINDOWS) -> pd.DataFrame:
    """Rolling mean / std ending 24 h before the target hour (shift(24)).

    Shifting by 24 rather than 1 keeps the features available for all 24
    steps of the day-ahead forecast.
    """
    out = df.copy()
    shifted = out[col].shift(cfg.HORIZON)
    for w in windows:
        out[f"roll_mean_{w}"] = shifted.rolling(w).mean()
        out[f"roll_std_{w}"] = shifted.rolling(w).std()
    return out


def add_measured_lag_features(df: pd.DataFrame,
                              cols=LAGGED_MEASURED) -> pd.DataFrame:
    """Other measured variables, 24 h lag and previous-day mean."""
    out = df.copy()
    for c in cols:
        out[f"{c}_lag24"] = out[c].shift(24)
        out[f"{c}_prev_day_mean"] = _previous_day_stats(
            out[c], c, stats=("mean",)).iloc[:, 0]
    return out


def add_measured_current_features(df: pd.DataFrame,
                                  cols=cfg.MEASURED_COLS) -> pd.DataFrame:
    """Same-hour measured variables (CONDITIONAL - not known in real time)."""
    out = df.copy()
    for c in cols:
        out[f"{c}_current"] = out[c]
    return out


def make_feature_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """Target plus every candidate feature; rows with NaN lags are dropped."""
    out = add_time_features(hourly)
    out = add_lag_features(out)
    out = add_previous_day_features(out)
    out = add_rolling_features(out)
    out = add_measured_lag_features(out)
    out = add_measured_current_features(out)
    keep = [cfg.TARGET] + [c for groups in FEATURE_GROUPS.values()
                           for c in groups]
    return out[keep].dropna()


FEATURE_GROUPS = {
    "calendar": ["hour", "dayofweek", "month", "is_weekend", "hour_sin",
                 "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "lags": [f"lag_{l}" for l in TARGET_LAGS] + ["same_hour_week_mean"]
            + [f"gap_prev_day_{s}" for s in ("mean", "max", "min", "last")],
    "rolling": [f"roll_{s}_{w}" for w in ROLL_WINDOWS for s in ("mean", "std")],
    "measured_lagged": [f"{c}_{s}" for c in LAGGED_MEASURED
                        for s in ("lag24", "prev_day_mean")],
    "measured_current": [f"{c}_current" for c in cfg.MEASURED_COLS],
}

# Feature sets compared in the ablation study (cumulative).
FEATURE_SETS = {
    "calendar": ["calendar"],
    "calendar+lags": ["calendar", "lags"],
    "calendar+lags+rolling": ["calendar", "lags", "rolling"],
    "all_genuine": ["calendar", "lags", "rolling", "measured_lagged"],
    "all_conditional": ["calendar", "lags", "rolling", "measured_lagged",
                        "measured_current"],
}
GENUINE_SETS = [k for k in FEATURE_SETS if k != "all_conditional"]


def columns_for(feature_set: str) -> list[str]:
    """List the columns belonging to a named feature set."""
    return [c for g in FEATURE_SETS[feature_set] for c in FEATURE_GROUPS[g]]
