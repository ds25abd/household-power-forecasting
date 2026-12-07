"""End-to-end forecasting pipeline (Parts 2-8 of the assignment).

Each model family writes its test-period forecasts to
``outputs/forecasts/<family>.csv``. On later runs those files are reused
unless ``refit=True``, so the notebooks and the evaluation step can be
re-run in seconds while the slow SARIMA fits are only done once.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as cfg
from . import data, evaluation as ev, features
from . import plotting as pl
from .models import benchmarks, feature_models, foundation, sarimax

BENCHMARK_NAMES = list(benchmarks.BENCHMARKS)
SARIMAX_VARIANTS = {
    "sarima": "none",
    "sarimax_calendar": "calendar",
    "sarimax_exog_lag24": "lag24",
    "sarimax_exog_conditional": "conditional",
}
CONDITIONAL_MODELS = {"sarimax_exog_conditional", "feature_model_conditional"}
FAMILY = {**{b: "benchmark" for b in BENCHMARK_NAMES},
          **{s: "SARIMA(X)" for s in SARIMAX_VARIANTS},
          "feature_model": "feature-based", "feature_model_conditional": "feature-based",
          "chronos_bolt": "foundation", "chronos2": "foundation",
          "chronos2_cov": "foundation"}


def _cached(name: str, refit: bool, builder):
    """Load outputs/forecasts/<name>.csv or build and save it."""
    path = cfg.FORECAST_DIR / f"{name}.csv"
    if path.exists() and not refit:
        print(f"  using cached {path.name}")
        return pd.read_csv(path, index_col=0, parse_dates=True)
    start = time.time()
    out = builder()
    out.to_csv(path)
    print(f"  built {path.name} in {time.time() - start:.0f} s")
    return out


# ---------------------------------------------------------------------------
# Model families
# ---------------------------------------------------------------------------
def run_benchmarks(y_train, y_test, refit=False) -> pd.DataFrame:
    return _cached("benchmarks", refit,
                   lambda: benchmarks.rolling_benchmarks(y_train, y_test))


def select_sarima_order(y_train: pd.Series, refit=False):
    """Two-stage AIC search (see models/sarimax.py); results cached as CSV."""
    window = y_train.iloc[-cfg.SARIMA_TRAIN_DAYS * 24:]
    s1_path = cfg.METRICS_DIR / "sarima_stage1_grid_aic.csv"
    s2_path = cfg.METRICS_DIR / "sarima_stage2_seasonal_aic.csv"
    if s1_path.exists() and not refit:
        stage1 = pd.read_csv(s1_path)
    else:
        print("  stage 1: 147 ARIMA(p,d,q) fits ...")
        stage1 = sarimax.grid_search_orders(window)
        stage1.to_csv(s1_path, index=False)
    if s2_path.exists() and not refit:
        stage2 = pd.read_csv(s2_path)
    else:
        print("  stage 2: seasonal refits of the two best converged orders ...")
        orders = sarimax.best_orders(stage1[stage1["converged"]], n=2)
        stage2 = sarimax.search_seasonal_orders(window, orders, n_jobs=6)
        stage2.to_csv(s2_path, index=False)
    best = stage2.dropna(subset=["aic"]).iloc[0]
    order = (int(best.p), int(best.d), int(best.q))
    seasonal = (int(best.P), int(best.D), int(best.Q), int(best.s))
    return order, seasonal, stage1, stage2


def run_sarimax(hourly_train, hourly_test, order, seasonal, refit=False):
    """Fit the four SARIMAX variants in parallel; cache forecasts + residuals."""
    paths = {n: cfg.FORECAST_DIR / f"{n}.csv" for n in SARIMAX_VARIANTS}
    resid_path = cfg.FORECAST_DIR / "sarima_residuals.csv"
    if all(p.exists() for p in paths.values()) and resid_path.exists() and not refit:
        print("  using cached SARIMAX forecasts")
        fcs = {n: pd.read_csv(p, index_col=0, parse_dates=True) for n, p in paths.items()}
        resid = pd.read_csv(resid_path, index_col=0, parse_dates=True).iloc[:, 0]
        return fcs, resid
    n_window = cfg.SARIMA_TRAIN_DAYS * 24
    window = hourly_train.iloc[-n_window:]
    context = hourly_train.iloc[-n_window - cfg.DAILY_PERIOD:-n_window]
    start = time.time()
    results = sarimax.fit_variants(window, hourly_test, order, seasonal,
                                   SARIMAX_VARIANTS, n_jobs=len(SARIMAX_VARIANTS),
                                   context=context)
    print(f"  fitted {len(results)} SARIMAX variants in {time.time() - start:.0f} s")
    summary_rows = []
    for name, r in results.items():
        r["forecast"].to_csv(paths[name])
        (cfg.MODEL_DIR / f"{name}_summary.txt").write_text(r["summary"])
        r["params"].to_csv(cfg.MODEL_DIR / f"{name}_params.csv")
        lb = r["ljung_box"]
        summary_rows.append({
            "model": name, "order": str(r["order"]),
            "seasonal_order": str(r["seasonal_order"]), "AIC": r["aic"],
            "BIC": r["bic"], "converged": r["converged"],
            "fit_seconds": r["fit_seconds"],
            **{f"LjungBox_p_lag{l}": lb.loc[l, "lb_pvalue"] for l in lb.index},
        })
    pd.DataFrame(summary_rows).to_csv(cfg.METRICS_DIR / "sarimax_fit_summary.csv",
                                      index=False)
    resid = results["sarima"]["resid"]
    resid.to_frame("resid").to_csv(resid_path)
    return {n: results[n]["forecast"] for n in SARIMAX_VARIANTS}, resid


def run_feature_models(hourly, y_train, refit=False):
    """Ablation over feature groups; pick the final set on validation MAE."""
    path = cfg.FORECAST_DIR / "feature_models.csv"
    abl_path = cfg.METRICS_DIR / "feature_ablation.csv"
    imp_path = cfg.METRICS_DIR / "feature_group_importance.csv"
    gain_path = cfg.METRICS_DIR / "feature_gain_importance.csv"
    if all(p.exists() for p in (path, abl_path, imp_path, gain_path)) and not refit:
        print("  using cached feature-model results")
        return (pd.read_csv(path, index_col=0, parse_dates=True),
                pd.read_csv(abl_path), pd.read_csv(imp_path),
                pd.read_csv(gain_path, index_col=0).iloc[:, 0])
    table = features.make_feature_table(hourly)
    result = feature_models.run_ablation(table, y_train)
    ablation = result["metrics"]
    genuine = ablation[ablation["feature_set"].isin(features.GENUINE_SETS)]
    best_set = genuine.sort_values("val_MAE").iloc[0]["feature_set"]
    ablation["selected"] = ablation["feature_set"] == best_set
    print(f"  selected feature set (validation MAE): {best_set}")

    preds = pd.DataFrame({
        "feature_model": result["predictions"][best_set],
        "feature_model_conditional": result["predictions"]["all_conditional"],
    })
    for name, series in result["predictions"].items():
        preds[f"xgb[{name}]"] = series

    best = result["models"][best_set]
    _, val, _ = result["splits"]
    perm = feature_models.grouped_permutation_importance(
        best["probe"], val[best["columns"]], val[cfg.TARGET])
    gain = feature_models.gain_importance(best["final"])
    best["final"].save_model(cfg.MODEL_DIR / "xgboost_feature_model.json")

    preds.to_csv(path)
    ablation.to_csv(abl_path, index=False)
    perm.to_csv(imp_path, index=False)
    gain.to_frame("total_gain").to_csv(gain_path)
    return preds, ablation, perm, gain


def run_foundation(hourly_train, hourly_test, refit=False):
    y_train, y_test = hourly_train[cfg.TARGET], hourly_test[cfg.TARGET]
    return {
        "chronos_bolt": _cached("chronos_bolt", refit,
                                lambda: foundation.chronos_bolt_forecast(y_train, y_test)),
        "chronos2": _cached("chronos2", refit, lambda: foundation.chronos2_forecast(
            hourly_train, hourly_test, use_covariates=False)),
        "chronos2_cov": _cached("chronos2_cov", refit, lambda: foundation.chronos2_forecast(
            hourly_train, hourly_test, use_covariates=True)),
    }


# ---------------------------------------------------------------------------
# Evaluation and outputs
# ---------------------------------------------------------------------------
def build_metrics(fc: pd.DataFrame, intervals: dict, y_train: pd.Series):
    metrics = ev.evaluate_forecasts(fc, y_train)
    metrics["family"] = metrics["model"].map(FAMILY)
    metrics["forecast_type"] = np.where(metrics["model"].isin(CONDITIONAL_MODELS),
                                        "conditional", "genuine")
    for name, frame in intervals.items():
        s = ev.interval_scores(fc["actual"], frame["lower"], frame["upper"])
        metrics.loc[metrics["model"] == name, "interval"] = (
            "95%" if name in SARIMAX_VARIANTS else "80%")
        metrics.loc[metrics["model"] == name, "coverage"] = s["coverage"]
        metrics.loc[metrics["model"] == name, "mean_width"] = s["mean_width"]

    bench = metrics[metrics["family"] == "benchmark"]
    reference = bench.sort_values("MASE").iloc[0]["model"]
    ref_mae = float(metrics.loc[metrics["model"] == reference, "MAE"].iloc[0])
    metrics["MAE_skill_vs_best_benchmark_%"] = 100 * (1 - metrics["MAE"] / ref_mae)
    dm = ev.dm_against_reference(fc, reference)
    metrics = metrics.merge(dm[["model", "DM_stat", "p_value"]].rename(
        columns={"p_value": "DM_p_value"}), on="model", how="left")
    return metrics, reference


def make_figures(fc, intervals, hourly, y_train, stage1, resid, ablation, perm,
                 gain, metrics, reference, order, seasonal):
    pl.save(pl.plot_benchmarks(fc, y_train), "10_benchmark_forecasts.png")
    pl.save(pl.plot_aic_grid(stage1), "11_sarima_aic_grid.png")
    pl.save(pl.plot_residual_diagnostics(
        resid, f"SARIMA{order}{seasonal[:3]}$_{{{seasonal[3]}}}$ residual diagnostics "
               "(training window)"), "12_sarima_residual_diagnostics.png")
    pl.save(pl.plot_interval_forecasts(
        fc["actual"], {n: intervals[n] for n in SARIMAX_VARIANTS},
        "SARIMA / SARIMAX forecasts with 95% prediction intervals", "95% interval"),
        "13_sarimax_forecasts.png")
    pl.save(pl.plot_ablation(ablation), "14_feature_ablation.png")
    pl.save(pl.plot_importance(perm, gain), "15_feature_importance.png")
    pl.save(pl.plot_interval_forecasts(
        fc["actual"], {n: intervals[n] for n in ("chronos_bolt", "chronos2", "chronos2_cov")},
        "Foundation-model forecasts (zero-shot) with 80% intervals", "80% interval"),
        "16_foundation_forecasts.png")
    main = [reference, "sarima", "sarimax_calendar", "feature_model",
            "chronos_bolt", "chronos2_cov"]
    pl.save(pl.plot_comparison_panels(fc, main[1:], reference),
            "17_forecast_comparison.png")
    pl.save(pl.plot_final_day(fc, hourly[cfg.TARGET], main), "18_final_24h_forecast.png")
    pl.save(pl.plot_error_diagnostics(fc, ev.error_by_horizon(fc), main),
            "19_error_diagnostics.png")
    ref_mase = float(metrics.loc[metrics["model"] == reference, "MASE"].iloc[0])
    pl.save(pl.plot_metric_bars(metrics, ref_mase), "20_model_comparison_mase.png")
    all_models = [c for c in fc.columns if c != "actual"]
    pl.save(pl.plot_all_models(fc, all_models, CONDITIONAL_MODELS),
            "21_all_model_forecasts.png")


def run_pipeline(refit: bool = False, refit_sarima_search: bool = False) -> pd.DataFrame:
    """Run Parts 2-8 end to end and write every forecast, metric and figure."""
    cfg.ensure_dirs()
    np.random.seed(cfg.RANDOM_STATE)

    print("[1/7] Loading hourly data")
    hourly = data.load_hourly_data()
    hourly_train, hourly_test = data.train_test_split(hourly)
    y_train, y_test = hourly_train[cfg.TARGET], hourly_test[cfg.TARGET]
    problem = {
        "target": cfg.TARGET, "frequency": "hourly mean (kW)",
        "horizon_hours": cfg.HORIZON, "forecast_origins": "every midnight of the test period",
        "train": [str(y_train.index[0]), str(y_train.index[-1])],
        "validation_for_xgboost": [str(y_train.index[-cfg.VAL_STEPS]), str(y_train.index[-1])],
        "test": [str(y_test.index[0]), str(y_test.index[-1])],
        "n_test_hours": len(y_test), "n_origins": len(y_test) // cfg.HORIZON,
        "sarima_training_window_days": cfg.SARIMA_TRAIN_DAYS,
        "metrics": ["MAE", "RMSE", "MASE (daily seasonal naive scale)", "Bias",
                    "interval coverage", "Diebold-Mariano vs best benchmark"],
    }
    (cfg.METRICS_DIR / "forecasting_problem.json").write_text(json.dumps(problem, indent=2))
    print(json.dumps(problem, indent=2))

    print("[2/7] Benchmarks")
    bench = run_benchmarks(y_train, y_test, refit)

    print("[3/7] SARIMA order selection")
    order, seasonal, stage1, stage2 = select_sarima_order(y_train, refit_sarima_search)
    print(f"  selected SARIMA{order}x{seasonal}")

    print("[4/7] SARIMA / SARIMAX variants")
    sx, resid = run_sarimax(hourly_train, hourly_test, order, seasonal, refit)

    print("[5/7] Feature-based model (XGBoost)")
    fm, ablation, perm, gain = run_feature_models(hourly, y_train, refit)

    print("[6/7] Foundation models (Chronos)")
    fd = run_foundation(hourly_train, hourly_test, refit)

    print("[7/7] Evaluation")
    fc = pd.DataFrame({"actual": y_test})
    fc = fc.join(bench)
    for name, frame in {**sx, **fd}.items():
        fc[name] = frame["mean"]
    fc["feature_model"] = fm["feature_model"]
    fc["feature_model_conditional"] = fm["feature_model_conditional"]
    fc = fc[["actual"] + BENCHMARK_NAMES + list(SARIMAX_VARIANTS)
            + ["feature_model", "feature_model_conditional"] + list(fd)]
    # Also save with the column names used in the module README template:
    # "sarimax" = best genuine SARIMAX variant (calendar terms) and
    # "foundation_model" = Chronos-2 with covariates.
    fc.assign(sarimax=fc["sarimax_calendar"], foundation_model=fc["chronos2_cov"]).to_csv(
        cfg.FORECAST_DIR / "all_forecasts.csv")

    intervals = {**sx, **fd}
    metrics, reference = build_metrics(fc, intervals, y_train)
    metrics.to_csv(cfg.METRICS_DIR / "model_comparison.csv", index=False)
    pd.concat({n: f[["lower", "upper"]] for n, f in intervals.items()}, axis=1).to_csv(
        cfg.FORECAST_DIR / "prediction_intervals.csv")
    ev.error_by_horizon(fc).to_csv(cfg.METRICS_DIR / "mae_by_hour.csv")

    make_figures(fc, intervals, hourly, y_train, stage1, resid, ablation, perm,
                 gain, metrics, reference, order, seasonal)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nStrongest benchmark: {reference}")
        print(metrics.round(3).to_string(index=False))
    return metrics
