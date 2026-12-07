"""Exploratory analysis helpers: summaries, decomposition, stationarity tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import adfuller, kpss

from . import config as cfg


def daily_missing_minutes(minute: pd.DataFrame) -> pd.Series:
    """Number of minutes per day with a missing target value."""
    return minute[cfg.TARGET].isna().resample("D").sum()


def summary_statistics(hourly: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of the hourly variables."""
    cols = [cfg.TARGET] + cfg.MEASURED_COLS + cfg.SUBMETER_COLS + ["Sub_metering_rest"]
    return hourly[cols].describe().T


def seasonal_profiles(y: pd.Series) -> dict[str, pd.DataFrame | pd.Series]:
    """Average demand by hour (weekday vs weekend), weekday and month."""
    df = y.to_frame("y")
    df["hour"] = df.index.hour
    df["day_type"] = np.where(df.index.dayofweek >= 5, "Weekend", "Weekday")
    return {
        "hour_by_daytype": df.pivot_table("y", "hour", "day_type", "mean"),
        "dayofweek": y.groupby(y.index.dayofweek).mean(),
        "month": y.resample("D").mean().groupby(lambda t: t.month).mean(),
        "hour_x_dow": df.pivot_table("y", df.index.hour, df.index.dayofweek, "mean"),
    }


def mstl_decomposition(y: pd.Series, periods=(cfg.DAILY_PERIOD, cfg.WEEKLY_PERIOD)):
    """Multiple seasonal-trend decomposition (Bandara et al., 2021)."""
    return MSTL(y, periods=list(periods)).fit()


def annual_decomposition(y: pd.Series):
    """STL of the daily mean series with a yearly period (365 days)."""
    daily = y.resample("D").mean()
    return STL(daily, period=365, robust=True).fit()


def adf_test(x: pd.Series) -> dict:
    """Augmented Dickey-Fuller. H0: unit root (non-stationary)."""
    stat, p, lags, nobs, crit, _ = adfuller(x.dropna(), autolag="AIC")
    return {"ADF_stat": stat, "ADF_p": p, "ADF_lags": lags,
            "ADF_crit_5%": crit["5%"]}


def kpss_test(x: pd.Series, regression: str = "c") -> dict:
    """KPSS. H0: (level) stationary. p-values are truncated to [0.01, 0.1]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, lags, crit = kpss(x.dropna(), regression=regression, nlags="auto")
    return {"KPSS_stat": stat, "KPSS_p": p, "KPSS_crit_5%": crit["5%"]}


def transformations(y: pd.Series) -> dict[str, pd.Series]:
    """The candidate differencing transformations tested for stationarity."""
    return {
        "level": y,
        "first difference (1-B)": y.diff(),
        "seasonal difference (1-B^24)": y.diff(cfg.DAILY_PERIOD),
        "both (1-B)(1-B^24)": y.diff(cfg.DAILY_PERIOD).diff(),
    }


def stationarity_table(y: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """ADF and KPSS for each transformation, with a joint verdict.

    The two tests have opposite null hypotheses, so they are read together:
    stationary only if ADF rejects AND KPSS does not reject.
    """
    rows = []
    for name, x in transformations(y).items():
        row = {"series": name, **adf_test(x), **kpss_test(x)}
        adf_stat = row["ADF_p"] < alpha
        kpss_stat = row["KPSS_p"] >= alpha
        row["verdict"] = ("stationary" if adf_stat and kpss_stat else
                          "non-stationary" if not adf_stat and not kpss_stat
                          else "conflicting (trend/seasonal non-stationarity)")
        rows.append(row)
    return pd.DataFrame(rows)
