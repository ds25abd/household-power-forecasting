"""Zero-shot forecasts from pretrained time-series foundation models.

* Chronos-Bolt (Ansari et al., 2024) - target history only.
* Chronos-2 (Ansari et al., 2025) - target only, and with covariates:
  measured variables as *past-only* covariates (their history up to the
  origin) and calendar variables as *known-future* covariates. Both kinds
  are available at the forecast origin, so this is a genuine forecast.

No fine-tuning is done: the models have never seen this household's data
apart from the context window passed at prediction time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .. import config as cfg

CAL_COVARIATES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]


def _origins(n_train: int, n_test: int, horizon: int) -> list[int]:
    """Integer positions (in train+test) of each daily forecast origin."""
    return [n_train + s for s in range(0, n_test, horizon)]


def _to_frame(quantiles: np.ndarray, index: pd.DatetimeIndex,
              levels=cfg.QUANTILES) -> pd.DataFrame:
    """Stack per-origin quantile arrays into one DataFrame on the test index."""
    q = quantiles.reshape(-1, len(levels))[:len(index)]
    out = pd.DataFrame(q, index=index, columns=[f"q{l}" for l in levels])
    out["mean"] = out["q0.5"]           # median is the point forecast
    out["lower"], out["upper"] = out["q0.1"], out["q0.9"]
    return out


def chronos_bolt_forecast(y_train: pd.Series, y_test: pd.Series,
                          model_id: str = cfg.CHRONOS_BOLT_MODEL,
                          context: int = cfg.CHRONOS_CONTEXT,
                          horizon: int = cfg.HORIZON) -> pd.DataFrame:
    """Rolling daily-origin 24 h forecasts with Chronos-Bolt (target only)."""
    from chronos import BaseChronosPipeline

    torch.manual_seed(cfg.RANDOM_STATE)
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu",
                                               torch_dtype=torch.float32)
    full = pd.concat([y_train, y_test]).to_numpy(dtype=np.float32)
    contexts = [torch.tensor(full[max(0, o - context):o])
                for o in _origins(len(y_train), len(y_test), horizon)]
    quantiles, _ = pipe.predict_quantiles(contexts, prediction_length=horizon,
                                          quantile_levels=cfg.QUANTILES)
    return _to_frame(quantiles.numpy(), y_test.index)


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    hour, dow = index.hour, index.dayofweek
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "is_weekend": (dow >= 5).astype(float),
    }, index=index)


def chronos2_forecast(data_train: pd.DataFrame, data_test: pd.DataFrame,
                      use_covariates: bool,
                      model_id: str = cfg.CHRONOS2_MODEL,
                      context: int = cfg.CHRONOS_CONTEXT,
                      horizon: int = cfg.HORIZON) -> pd.DataFrame:
    """Rolling daily-origin 24 h forecasts with Chronos-2.

    Each origin is passed as a separate series (item_id) whose context ends
    at the origin. With ``use_covariates`` the context also holds the measured
    variables (past-only) and calendar features (also supplied for the 24
    future hours through ``future_df``).
    """
    from chronos import Chronos2Pipeline

    torch.manual_seed(cfg.RANDOM_STATE)
    pipe = Chronos2Pipeline.from_pretrained(model_id, device_map="cpu")
    full = pd.concat([data_train, data_test])
    cols = [cfg.TARGET] + (cfg.MEASURED_COLS if use_covariates else [])
    frame = full[cols].rename(columns={cfg.TARGET: "target"})
    if use_covariates:
        frame = frame.join(_calendar(full.index))

    past, future = [], []
    for k, o in enumerate(_origins(len(data_train), len(data_test), horizon)):
        ctx = frame.iloc[max(0, o - context):o].copy()
        ctx["item_id"] = k
        past.append(ctx)
        if use_covariates:
            fut = _calendar(full.index[o:o + horizon])
            fut["item_id"] = k
            future.append(fut)

    df = (pd.concat(past).rename_axis("timestamp").reset_index())
    future_df = (pd.concat(future).rename_axis("timestamp").reset_index()
                 if use_covariates else None)
    pred = pipe.predict_df(df, future_df=future_df, prediction_length=horizon,
                           quantile_levels=cfg.QUANTILES, target="target",
                           context_length=context)
    pred = pred.sort_values(["item_id", "timestamp"])
    q = pred[[str(l) for l in cfg.QUANTILES]].to_numpy()
    return _to_frame(q, data_test.index)
