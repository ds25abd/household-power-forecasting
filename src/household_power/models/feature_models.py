"""Feature-based forecasting with XGBoost: training, ablation and importance.

Data are split chronologically into train / validation / test. The
validation block (the 14 days before the test period) is used for early
stopping and for choosing the feature set, so the test period is never used
to make modelling decisions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .. import config as cfg
from .. import evaluation as ev
from ..features import FEATURE_GROUPS, FEATURE_SETS, columns_for


def split_table(table: pd.DataFrame):
    """Chronological train / validation / test split of the feature table."""
    test = table.iloc[-cfg.TEST_STEPS:]
    val = table.iloc[-(cfg.TEST_STEPS + cfg.VAL_STEPS):-cfg.TEST_STEPS]
    train = table.iloc[:-(cfg.TEST_STEPS + cfg.VAL_STEPS)]
    return train, val, test


def _fit_one(X_train, y_train, X_val, y_val, overrides: dict):
    """Fit one configuration with early stopping on the validation block."""
    params = {**cfg.XGB_PARAMS, **overrides}
    model = XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model, ev.mae(y_val, model.predict(X_val))


def fit_xgb(X_train, y_train, X_val, y_val):
    """Small validation-based tuning, then refit on train + validation.

    The grid (tree depth x loss) is scored on the validation block only, so
    the test period plays no part in model selection. The final model is
    refitted on train + validation with the number of trees found by early
    stopping, so the most recent two weeks are learnt from as well.
    """
    best = None
    for overrides in cfg.XGB_GRID:
        model, score = _fit_one(X_train, y_train, X_val, y_val, overrides)
        if best is None or score < best[1]:
            best = (model, score, overrides)
    probe, _, overrides = best
    n_trees = probe.best_iteration + 1

    params = {k: v for k, v in {**cfg.XGB_PARAMS, **overrides}.items()
              if k != "early_stopping_rounds"}
    params["n_estimators"] = n_trees
    final = XGBRegressor(**params)
    final.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    final.selected_params_ = {**overrides, "n_estimators": n_trees}
    return probe, final, n_trees


def run_ablation(table: pd.DataFrame, y_train_full: pd.Series) -> dict:
    """Fit one model per feature set and score it on validation and test.

    Returns the metrics table, the test predictions of every set and the
    fitted models (validation-stage ``probe`` and refitted ``final``).
    """
    train, val, test = split_table(table)
    rows, preds, models = [], {}, {}
    for name in FEATURE_SETS:
        cols = columns_for(name)
        probe, final, n_trees = fit_xgb(train[cols], train[cfg.TARGET],
                                        val[cols], val[cfg.TARGET])
        val_pred = probe.predict(val[cols])
        test_pred = final.predict(test[cols])
        preds[name] = pd.Series(test_pred, index=test.index)
        models[name] = {"probe": probe, "final": final, "columns": cols}
        rows.append({
            "feature_set": name, "n_features": len(cols), "n_trees": n_trees,
            "max_depth": final.selected_params_["max_depth"],
            "objective": final.selected_params_["objective"],
            "val_MAE": ev.mae(val[cfg.TARGET], val_pred),
            "val_RMSE": ev.rmse(val[cfg.TARGET], val_pred),
            "test_MAE": ev.mae(test[cfg.TARGET], test_pred),
            "test_RMSE": ev.rmse(test[cfg.TARGET], test_pred),
            "test_MASE": ev.mase(test[cfg.TARGET], test_pred, y_train_full),
        })
    return {"metrics": pd.DataFrame(rows), "predictions": pd.DataFrame(preds),
            "models": models, "splits": (train, val, test)}


def grouped_permutation_importance(model, X: pd.DataFrame, y: pd.Series,
                                   n_repeats: int = 10,
                                   seed: int = cfg.RANDOM_STATE) -> pd.DataFrame:
    """Increase in MAE when all features of one group are shuffled together.

    Shuffling a whole group (rather than single columns) avoids under-rating
    groups whose features are highly correlated with each other, such as
    lag_24 / lag_25 / lag_26.
    """
    rng = np.random.default_rng(seed)
    base = ev.mae(y, model.predict(X))
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        increases = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].values[perm]
            increases.append(ev.mae(y, model.predict(Xp)) - base)
        rows.append({"group": group, "n_features": len(cols),
                     "mae_increase": np.mean(increases),
                     "mae_increase_std": np.std(increases)})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False)


def gain_importance(model: XGBRegressor, top: int = 20) -> pd.Series:
    """XGBoost total-gain importance of the top features."""
    gain = model.get_booster().get_score(importance_type="total_gain")
    return pd.Series(gain).sort_values(ascending=False).head(top)
