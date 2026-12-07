"""SARIMA / SARIMAX: AIC order search, fitting, rolling forecasts, diagnostics.

Order selection is done in two stages because a SARIMA model with a 24-hour
seasonal component takes several minutes to fit on this machine:

1. Stage 1 - the full grid p = 0..6, d = 0..2, q = 0..6 (147 models) is fitted
   to the *seasonally differenced* series (1 - B^24) y_t. Seasonal differencing
   is justified by the stationarity analysis (strong ACF spikes at lags 24, 48,
   ...). These non-seasonal fits are fast, so every combination is tried.
2. Stage 2 - the best non-seasonal orders from stage 1 are refitted to the
   original series with seasonal terms (P, D, Q, 24) and the final model is
   the one with the lowest AIC.
"""

from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as cfg


def _fit(y, order, seasonal_order=(0, 0, 0, 0), exog=None,
         maxiter=cfg.SARIMA_MAXITER, restarts: int = 2):
    """Fit one SARIMAX model quietly and return the results object.

    If L-BFGS stops at the iteration limit without converging, the fit is
    warm-restarted from the parameters it reached (up to ``restarts`` times),
    which is cheaper than a single very long run and usually converges.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order)
        res = model.fit(disp=False, maxiter=maxiter)
        for _ in range(restarts):
            if res.mle_retvals.get("converged", False):
                break
            res = model.fit(start_params=res.params, disp=False, maxiter=maxiter)
        return res


def _score_order(y, order, seasonal_order=(0, 0, 0, 0),
                 maxiter: int = cfg.SARIMA_MAXITER) -> dict:
    """Fit a model and return its information criteria (NaN if it fails)."""
    start = time.time()
    try:
        res = _fit(y, order, seasonal_order, maxiter=maxiter)
        aic, bic = res.aic, res.bic
        converged = bool(res.mle_retvals.get("converged", False))
    except Exception:          # numerical failure for an extreme order
        aic, bic, converged = np.nan, np.nan, False
    p, d, q = order
    P, D, Q, s = seasonal_order
    return dict(p=p, d=d, q=q, P=P, D=D, Q=Q, s=s, aic=aic, bic=bic,
                converged=converged, seconds=round(time.time() - start, 1))


def grid_search_orders(y_window: pd.Series, n_jobs: int = -1) -> pd.DataFrame:
    """Stage 1: loop over every (p, d, q) in the assignment ranges.

    The models are fitted to the seasonally differenced series, so the AIC
    reflects how well each ARIMA(p, d, q) explains what is left after the
    daily cycle has been removed.
    """
    y_sdiff = y_window.diff(cfg.DAILY_PERIOD).dropna()
    orders = list(itertools.product(cfg.P_RANGE, cfg.D_RANGE, cfg.Q_RANGE))
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_score_order)(y_sdiff, order, maxiter=cfg.STAGE1_MAXITER)
        for order in orders)
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def search_seasonal_orders(y_window: pd.Series, orders: list[tuple],
                           n_jobs: int = -1) -> pd.DataFrame:
    """Stage 2: refit the best orders with each seasonal candidate (s = 24)."""
    jobs = [(o, (*so, cfg.DAILY_PERIOD))
            for o in orders for so in cfg.SEASONAL_CANDIDATES]
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_score_order)(y_window, o, so) for o, so in jobs)
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def best_orders(table: pd.DataFrame, n: int = 1) -> list[tuple]:
    """Return the n best (p, d, q) tuples from an AIC table."""
    top = table.dropna(subset=["aic"]).head(n)
    return [tuple(int(v) for v in r) for r in top[["p", "d", "q"]].values]


def build_exog(data: pd.DataFrame, kind: str) -> pd.DataFrame | None:
    """Exogenous regressors for the SARIMAX variants.

    * ``none``        - target only (SARIMA).
    * ``calendar``    - weekend dummy and weekend x time-of-day terms. These
                        are known in advance, so the forecast is genuine.
    * ``lag24``       - measured variables from 24 hours earlier; known at the
                        forecast origin for every step of a 24 h horizon.
    * ``conditional`` - measured variables at the *same* hour. Using the
                        realised test values makes this a conditional forecast
                        (it would not be available in real time).
    """
    if kind == "none":
        return None
    if kind == "calendar":
        hour = data.index.hour
        weekend = (data.index.dayofweek >= 5).astype(float)
        return pd.DataFrame({
            "is_weekend": weekend,
            "weekend_hour_sin": weekend * np.sin(2 * np.pi * hour / 24),
            "weekend_hour_cos": weekend * np.cos(2 * np.pi * hour / 24),
        }, index=data.index)
    if kind == "lag24":
        return data[cfg.MEASURED_COLS].shift(cfg.DAILY_PERIOD).add_suffix("_lag24")
    if kind == "conditional":
        return data[cfg.MEASURED_COLS].copy()
    raise ValueError(f"Unknown exog kind: {kind}")


def rolling_forecast(res, y_test: pd.Series, exog_test: pd.DataFrame | None,
                     horizon: int = cfg.HORIZON, alpha: float = cfg.CI_ALPHA
                     ) -> pd.DataFrame:
    """Daily-origin 24 h forecasts over the test period, parameters held fixed.

    At each origin the fitted model is extended with the observations seen so
    far (``append`` with ``refit=False`` just runs the Kalman filter), then a
    24-step forecast with a (1 - alpha) prediction interval is produced.
    """
    pieces = []
    for start in range(0, len(y_test), horizon):
        if start == 0:
            current = res
        else:
            current = res.append(
                y_test.iloc[:start],
                exog=None if exog_test is None else exog_test.iloc[:start],
                refit=False)
        steps = min(horizon, len(y_test) - start)
        ex = None if exog_test is None else exog_test.iloc[start:start + steps]
        fc = current.get_forecast(steps=steps, exog=ex)
        ci = fc.conf_int(alpha=alpha)
        pieces.append(pd.DataFrame({
            "mean": fc.predicted_mean.values,
            "lower": ci.iloc[:, 0].values,
            "upper": ci.iloc[:, 1].values,
        }, index=y_test.index[start:start + steps]))
    return pd.concat(pieces)


def ljung_box(resid: pd.Series, lags=(24, 48, 168)) -> pd.DataFrame:
    """Ljung-Box test of residual autocorrelation at the given lags."""
    return acorr_ljungbox(resid.dropna(), lags=list(lags), return_df=True)


def fit_and_forecast(name: str, data_window: pd.DataFrame,
                     data_test: pd.DataFrame, exog_kind: str,
                     order: tuple, seasonal_order: tuple,
                     context: pd.DataFrame | None = None) -> dict:
    """Fit one SARIMAX variant on the training window and forecast the test.

    ``context`` holds the hours just before the window so that lagged
    regressors exist for the first rows of the window. Returns plain data
    (not the large results object) so it can run in parallel workers.
    """
    pre = 0 if context is None else len(context)
    parts = [data_window, data_test] if context is None else [context, data_window, data_test]
    exog = build_exog(pd.concat(parts), exog_kind)
    if exog is not None:
        exog = exog.iloc[pre:]
    n = len(data_window)
    exog_train = None if exog is None else exog.iloc[:n]
    exog_test = None if exog is None else exog.iloc[n:]
    y_train = data_window[cfg.TARGET]
    y_test = data_test[cfg.TARGET]

    start = time.time()
    res = _fit(y_train, order, seasonal_order, exog=exog_train)
    fit_seconds = time.time() - start
    fc = rolling_forecast(res, y_test, exog_test)

    # Drop the first (s + d) residuals: they are dominated by the diffuse
    # initialisation of the differencing and are not true one-step errors.
    burn = seasonal_order[3] * seasonal_order[1] + order[1]
    resid = res.resid.iloc[burn:]
    return dict(
        name=name, exog_kind=exog_kind, order=order,
        seasonal_order=seasonal_order, aic=res.aic, bic=res.bic,
        params=res.params, summary=str(res.summary()), forecast=fc,
        resid=resid, ljung_box=ljung_box(resid), fit_seconds=fit_seconds,
        converged=bool(res.mle_retvals.get("converged", False)),
    )


def fit_variants(data_window: pd.DataFrame, data_test: pd.DataFrame,
                 order: tuple, seasonal_order: tuple,
                 variants: dict[str, str], n_jobs: int = -1,
                 context: pd.DataFrame | None = None) -> dict[str, dict]:
    """Fit several SARIMAX variants (name -> exog kind) in parallel."""
    out = Parallel(n_jobs=n_jobs)(
        delayed(fit_and_forecast)(name, data_window, data_test, kind,
                                  order, seasonal_order, context)
        for name, kind in variants.items())
    return {r["name"]: r for r in out}
