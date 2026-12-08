"""All figures for the report. Every function returns a matplotlib Figure.

Style: one fixed categorical colour order (colour follows the model, never
its rank), thin lines, light grid, readable axis labels for an A4 report.
"""

from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:      # headless backend for scripts
    matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from . import config as cfg

# Validated categorical palette (fixed order) and neutral inks.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
     "#6a4ce2", "#ec4647"]
INK = "#1f1f1f"
MUTED = "#8a8a8a"
BLUE_SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
            "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK,
    "xtick.color": "#555555", "ytick.color": "#555555",
    "legend.frameon": False, "lines.linewidth": 1.5,
})

YLABEL = "Global active power (kW)"


def save(fig, name: str, show: bool = False) -> None:
    """Save a figure to outputs/figures and close it (optionally display it
    first, for use in notebooks)."""
    if show:
        from IPython.display import display
        display(fig)
    cfg.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.FIGURE_DIR / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def plot_missing(daily_missing: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.bar(daily_missing.index, daily_missing.values / 60, width=1.0, color=C[0])
    ax.set_ylabel("Missing hours per day")
    ax.set_xlabel("Date")
    ax.set_title("Missing measurements in the raw one-minute data")
    return fig


def plot_series_overview(y: pd.Series, test_start: pd.Timestamp):
    """Full hourly series with daily and 30-day means, plus a 2-week zoom."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), height_ratios=[1.3, 1])
    ax = axes[0]
    ax.plot(y.index, y.values, color="#c9c9c9", lw=0.3, label="Hourly")
    daily = y.resample("D").mean()
    ax.plot(daily.index, daily.values, color=C[0], lw=0.8, label="Daily mean")
    ax.plot(daily.index, daily.rolling(30, center=True).mean(), color=C[1],
            lw=2, label="30-day rolling mean")
    ax.axvline(test_start, color=INK, ls="--", lw=1)
    ax.text(test_start, -0.35, "test ", ha="right", va="top", fontsize=9)
    ax.set_ylabel(YLABEL)
    ax.set_title("Hourly household demand, Dec 2006 - Nov 2010")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))

    ax = axes[1]
    zoom = y.loc[test_start - pd.Timedelta(days=14):test_start - pd.Timedelta(hours=1)]
    ax.plot(zoom.index, zoom.values, color=C[0], lw=1.2)
    for day in pd.date_range(zoom.index[0].normalize(), zoom.index[-1], freq="D"):
        if day.dayofweek >= 5:
            ax.axvspan(day, day + pd.Timedelta(days=1), color="#f1f1f1", lw=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.set_ylabel(YLABEL)
    ax.set_title("Two weeks before the test period (weekends shaded)")
    fig.tight_layout()
    return fig


def plot_seasonal_profiles(profiles: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    hb = profiles["hour_by_daytype"]
    for i, col in enumerate(["Weekday", "Weekend"]):
        axes[0].plot(hb.index, hb[col], color=C[i], marker="o", ms=3, label=col)
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Mean power (kW)")
    axes[0].set_title("Daily profile")
    axes[0].legend()

    dow = profiles["dayofweek"]
    axes[1].bar(range(7), dow.values, color=C[0], width=0.7)
    axes[1].set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[1].set_title("Weekly profile")
    axes[1].set_ylabel("Mean power (kW)")

    mon = profiles["month"]
    axes[2].bar(mon.index, mon.values, color=C[0], width=0.7)
    axes[2].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[2].set_title("Annual profile")
    axes[2].set_ylabel("Mean power (kW)")
    fig.tight_layout()
    return fig


def plot_heatmap(hour_x_dow: pd.DataFrame):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(hour_x_dow.values, aspect="auto", cmap=cmap, origin="upper")
    ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_yticks(range(0, 24, 3))
    ax.set_ylabel("Hour of day")
    ax.grid(False)
    ax.set_title("Mean demand by hour and weekday")
    fig.colorbar(im, ax=ax, label="Mean power (kW)")
    return fig


def plot_mstl(res, title: str):
    comps = [("Observed", res.observed), ("Trend", res.trend)]
    comps += [(f"Seasonal ({c.split('_')[1]} h)", res.seasonal[c])
              for c in res.seasonal.columns]
    comps.append(("Remainder", res.resid))
    fig, axes = plt.subplots(len(comps), 1, figsize=(10, 7.5), sharex=True)
    for ax, (name, s) in zip(axes, comps):
        ax.plot(s.index, s.values, color=C[0] if name != "Remainder" else MUTED,
                lw=0.8)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[0].set_title(title)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_annual_stl(res):
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.5), sharex=True)
    for ax, (name, s) in zip(axes, [("Daily mean", res.observed),
                                     ("Trend", res.trend),
                                     ("Yearly seasonal", res.seasonal)]):
        ax.plot(s.index, s.values, color=C[0], lw=0.9)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[0].set_title("STL decomposition of daily mean demand (period = 365 days)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_acf_pacf_grid(series: dict[str, pd.Series], lags: int = 192):
    """ACF and PACF for each transformation (rows) - used to choose d and D."""
    # Wide, short panels so the figure stays readable at full page width.
    fig, axes = plt.subplots(len(series), 2, figsize=(11, 1.6 * len(series)),
                             sharex=True)
    for row, (name, x) in enumerate(series.items()):
        x = x.dropna()
        plot_acf(x, lags=lags, ax=axes[row, 0], color=C[0], vlines_kwargs={"colors": C[0]},
                 markersize=2, title=f"ACF - {name}")
        plot_pacf(x, lags=lags, ax=axes[row, 1], color=C[0], vlines_kwargs={"colors": C[0]},
                  markersize=2, method="ywm", title=f"PACF - {name}")
        for ax in axes[row]:
            ax.set_xticks(range(0, lags + 1, 24))
            ax.title.set_fontsize(10)
    for ax in axes[-1]:
        ax.set_xlabel("Lag (hours)")
    fig.tight_layout()
    return fig


def plot_correlation(hourly: pd.DataFrame):
    from matplotlib.colors import LinearSegmentedColormap
    cols = [cfg.TARGET] + cfg.MEASURED_COLS + cfg.SUBMETER_COLS + ["Sub_metering_rest"]
    corr = hourly[cols].corr()
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#1757ac", "#84b9f3", "#f2f2f2", "#f7a27a", "#c4441a"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    labels = [c.replace("Global_", "G_").replace("Sub_metering_", "Sub_") for c in cols]
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color=INK)
    ax.grid(False)
    ax.set_title("Correlation between hourly variables")
    fig.colorbar(im, ax=ax, label="Pearson r")
    return fig


# ---------------------------------------------------------------------------
# Modelling figures
# ---------------------------------------------------------------------------
# Fixed colour per model (colour follows the entity in every chart).
MODEL_COLORS = {
    "seasonal_naive_daily": C[0], "seasonal_naive_weekly": C[1],
    "mean": C[2], "naive": C[3], "drift": C[4],
    "sarima": C[0], "sarimax_calendar": C[6], "sarimax_exog_lag24": C[2],
    "sarimax_exog_conditional": C[4],
    "feature_model": C[5], "feature_model_conditional": C[4],
    "chronos_bolt": C[2], "chronos2": C[3], "chronos2_cov": C[7],
}
LABELS = {
    "seasonal_naive_daily": "Seasonal naive (daily)",
    "seasonal_naive_weekly": "Seasonal naive (weekly)",
    "mean": "Mean", "naive": "Naive", "drift": "Drift",
    "sarima": "SARIMA", "sarimax_calendar": "SARIMAX + calendar",
    "sarimax_exog_lag24": "SARIMAX + measured (lag 24)",
    "sarimax_exog_conditional": "SARIMAX + measured (conditional)",
    "feature_model": "XGBoost", "feature_model_conditional": "XGBoost (conditional)",
    "chronos_bolt": "Chronos-Bolt", "chronos2": "Chronos-2",
    "chronos2_cov": "Chronos-2 + covariates",
}


REFERENCE_STYLE = {"color": "#7a7a7a", "ls": "--"}


def label(name: str) -> str:
    return LABELS.get(name, name)


def _style(name: str, reference: str | None = None) -> dict:
    """Line style for a model; the reference benchmark is grey and dashed."""
    if name == reference:
        return dict(REFERENCE_STYLE)
    return {"color": MODEL_COLORS.get(name, C[0]), "ls": "-"}


def _shade_origins(ax, index, horizon=cfg.HORIZON):
    for t in index[::horizon]:
        ax.axvline(t, color="#e3e3e3", lw=0.6, zorder=0)


def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def plot_benchmarks(fc: pd.DataFrame, history: pd.Series):
    fig, ax = plt.subplots(figsize=(11, 4))
    hist = history.iloc[-3 * 24:]
    ax.plot(hist.index, hist.values, color=MUTED, lw=1, label="Training data")
    ax.plot(fc.index, fc["actual"], color=INK, lw=1.4, label="Actual (test)")
    for name in ["mean", "naive", "drift", "seasonal_naive_daily",
                 "seasonal_naive_weekly"]:
        ax.plot(fc.index, fc[name], color=MODEL_COLORS[name], lw=1.1,
                label=label(name), alpha=0.95)
    _shade_origins(ax, fc.index)
    _date_axis(ax)
    ax.set_ylabel(YLABEL)
    ax.set_title("Benchmark forecasts - 24 h ahead from each midnight of the test period")
    ax.legend(ncol=4, loc="upper left", fontsize=8.5)
    return fig


def plot_aic_grid(stage1: pd.DataFrame, n_selected: int = 2):
    """Stage-1 AIC for every (p, q), one panel per d.

    x = optimiser did not converge; boxes = orders taken forward to stage 2
    (the best converged models).
    """
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq_r", BLUE_SEQ[::-1])
    ds = sorted(stage1["d"].unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(11, 3.8))
    vmin, vmax = stage1["aic"].min(), stage1["aic"].quantile(0.9)
    chosen = stage1[stage1["converged"]].nsmallest(n_selected, "aic")
    for ax, d in zip(axes, ds):
        sub = stage1[stage1["d"] == d]
        grid = sub.pivot(index="p", columns="q", values="aic")
        im = ax.imshow(grid.values, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        for _, r in sub[~sub["converged"]].iterrows():
            ax.text(r["q"], r["p"], "x", ha="center", va="center", color="white",
                    fontsize=9)
        for _, r in chosen[chosen["d"] == d].iterrows():
            ax.add_patch(plt.Rectangle((r["q"] - 0.5, r["p"] - 0.5), 1, 1,
                                       fill=False, ec=C[7], lw=2.2))
        ax.set_xticks(range(grid.shape[1]), grid.columns)
        ax.set_yticks(range(grid.shape[0]), grid.index)
        ax.set_xlabel("q")
        ax.set_ylabel("p")
        ax.set_title(f"d = {d}")
        ax.grid(False)
    fig.colorbar(im, ax=axes, label="AIC (lower is better)", shrink=0.85)
    fig.suptitle("Stage 1: AIC of ARIMA(p, d, q) on the seasonally differenced series\n"
                 "(red boxes = best converged orders taken to stage 2; x = not converged)",
                 fontweight="bold", fontsize=10.5)
    return fig


def plot_residual_diagnostics(resid: pd.Series, title: str):
    from scipy import stats
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    ax = axes[0, 0]
    ax.plot(resid.index, resid.values, color=C[0], lw=0.6)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title("Residuals over time")
    ax.set_ylabel("Residual (kW)")
    _date_axis(ax)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))

    ax = axes[0, 1]
    ax.hist(resid, bins=50, density=True, color=C[0], alpha=0.8, ec="white", lw=0.4)
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), color=C[1],
            lw=2, label="Normal fit")
    ax.set_title(f"Distribution (skew {stats.skew(resid):.2f}, "
                 f"kurtosis {stats.kurtosis(resid):.2f})")
    ax.set_xlabel("Residual (kW)")
    ax.legend()

    plot_acf(resid, lags=72, ax=axes[1, 0], color=C[0],
             vlines_kwargs={"colors": C[0]}, markersize=2,
             title="ACF of residuals")
    axes[1, 0].set_xticks(range(0, 73, 12))
    axes[1, 0].set_xlabel("Lag (hours)")

    ax = axes[1, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=6, color=C[0], alpha=0.6)
    ax.plot(osm, slope * np.asarray(osm) + intercept, color=C[1], lw=1.5)
    ax.set_title("Normal Q-Q plot")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Sample quantiles")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_interval_forecasts(actual: pd.Series, models: dict[str, pd.DataFrame],
                            title: str, interval_label: str):
    """One panel per model: actual, point forecast and prediction interval."""
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 2.6 * len(models)),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, fc) in zip(axes, models.items()):
        col = MODEL_COLORS.get(name, C[0])
        ax.fill_between(fc.index, fc["lower"], fc["upper"], color=col, alpha=0.18,
                        lw=0, label=interval_label)
        ax.plot(actual.index, actual.values, color=INK, lw=1.1, label="Actual")
        ax.plot(fc.index, fc["mean"], color=col, lw=1.4, label=label(name))
        _shade_origins(ax, fc.index)
        ax.set_ylabel("kW")
        ax.set_ylim(min(0, fc["lower"].min()) * 1.1, actual.max() * 1.3)
        ax.set_title(label(name), loc="left", fontsize=10)
        ax.legend(ncol=3, loc="upper right", fontsize=8.5)
    _date_axis(axes[-1])
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_ablation(metrics: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(metrics))
    ax.bar(x - 0.2, metrics["val_MAE"], 0.38, color=C[0], label="Validation MAE")
    ax.bar(x + 0.2, metrics["test_MAE"], 0.38, color=C[1], label="Test MAE")
    for i, (v, t) in enumerate(zip(metrics["val_MAE"], metrics["test_MAE"])):
        ax.text(i - 0.2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, t + 0.01, f"{t:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [s.replace("+", " +\n") .replace("_", " ")
                      for s in metrics["feature_set"]], fontsize=8.5)
    ax.set_ylabel("MAE (kW)")
    ax.set_title("XGBoost feature-group ablation (cumulative feature sets)")
    ax.legend()
    return fig


def plot_importance(perm: pd.DataFrame, gain: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1, 1.3])
    ax = axes[0]
    p = perm.iloc[::-1]
    ax.barh(p["group"], p["mae_increase"], xerr=p["mae_increase_std"],
            color=C[0], height=0.6, error_kw={"lw": 1, "ecolor": MUTED})
    ax.set_xlabel("Increase in validation MAE when shuffled (kW)")
    ax.set_title("Grouped permutation importance")
    ax = axes[1]
    g = gain.iloc[::-1]
    ax.barh(g.index, g.values / g.values.sum() * 100, color=C[1], height=0.6)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("Top features by XGBoost gain")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def plot_comparison_panels(fc: pd.DataFrame, models: list[str], reference: str):
    """Small multiples: each model against the actual and the best benchmark."""
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 2.1 * len(models)),
                             sharex=True, sharey=True)
    for ax, name in zip(axes, models):
        ax.plot(fc.index, fc["actual"], color=INK, lw=1.1, label="Actual")
        ax.plot(fc.index, fc[reference], lw=1, **REFERENCE_STYLE,
                label=f"{label(reference)} (best benchmark)")
        ax.plot(fc.index, fc[name], color=MODEL_COLORS.get(name, C[0]), lw=1.4,
                label=label(name))
        _shade_origins(ax, fc.index)
        ax.set_ylabel("kW")
        ax.set_ylim(0, fc["actual"].max() * 1.32)
        ax.legend(ncol=3, loc="upper right", fontsize=8)
    _date_axis(axes[-1])
    fig.suptitle("Test-period forecasts (24 h ahead from each midnight)",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_final_day(fc: pd.DataFrame, history: pd.Series, models: list[str]):
    """The last 24-hour forecast of the test period, all main models."""
    day = fc.iloc[-cfg.HORIZON:]
    hist = history.loc[:day.index[0]].iloc[-2 * 24 - 1:-1]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(hist.index, hist.values, color="#bdbdbd", lw=1, label="Observed history")
    ax.plot(day.index, day["actual"], color=INK, lw=2, label="Actual")
    for name in models:
        ax.plot(day.index, day[name], lw=1.4, label=label(name),
                **_style(name, models[0]))
    ax.axvline(day.index[0], color=INK, ls=":", lw=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.set_ylabel(YLABEL)
    ax.set_title(f"Final 24 h forecast from origin {day.index[0]:%Y-%m-%d %H:%M}")
    ax.legend(ncol=2, fontsize=8.5, loc="upper left")
    return fig


def plot_error_diagnostics(fc: pd.DataFrame, by_horizon: pd.DataFrame,
                           models: list[str]):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax = axes[0]
    ref = models[0]
    for name in models:
        ax.plot(by_horizon.index, by_horizon[name], lw=1.4, label=label(name),
                **_style(name, ref))
    ax.set_xlabel("Hour of the forecast day")
    ax.set_ylabel("MAE (kW)")
    ax.set_title("MAE by hour of day")
    ax.set_xticks(range(1, 25, 4), range(0, 24, 4))
    ax = axes[1]
    errs = [(fc[m] - fc["actual"]).to_numpy() for m in models]
    bp = ax.boxplot(errs, vert=False, showfliers=False, patch_artist=True,
                    widths=0.6, medianprops={"color": INK})
    for patch, name in zip(bp["boxes"], models):
        patch.set_facecolor(_style(name, ref)["color"])
        patch.set_alpha(0.7)
    ax.set_yticks(range(1, len(models) + 1), [label(m) for m in models], fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Forecast - actual (kW)")
    ax.set_title("Error distribution (no outliers)")
    ax = axes[2]
    daily = (fc.drop(columns="actual").sub(fc["actual"], axis=0).abs()
             .resample("D").mean())
    for name in models:
        ax.plot(daily.index, daily[name], marker="o", ms=3, lw=1.2,
                **_style(name, ref))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.set_ylabel("Daily MAE (kW)")
    ax.set_title("MAE per forecast day")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, ncol=len(models), loc="lower center",
               bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_metric_bars(metrics: pd.DataFrame, reference_mase: float):
    m = metrics.sort_values("MASE", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(m) + 1.2))
    colors = [MODEL_COLORS.get(n, C[0]) for n in m["model"]]
    ax.barh([label(n) for n in m["model"]], m["MASE"], color=colors, height=0.65)
    for i, v in enumerate(m["MASE"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(reference_mase, color=INK, ls="--", lw=1)
    ax.text(reference_mase, len(m) - 0.4, " best benchmark", fontsize=8, va="bottom")
    ax.set_xlabel("MASE on the 14-day test period (lower is better)")
    ax.set_title("Model comparison")
    return fig


def plot_all_models(fc: pd.DataFrame, models: list[str], conditional: set[str]):
    """Small multiples of every model's test-period forecast against the actual."""
    ncols = 2
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 1.75 * nrows),
                             sharex=True, sharey=True)
    for ax, name in zip(axes.flat, models):
        ax.plot(fc.index, fc["actual"], color=INK, lw=0.8)
        ax.plot(fc.index, fc[name], color=MODEL_COLORS.get(name, C[0]), lw=1.1)
        tag = "" if name not in conditional or "conditional" in label(name) else "  (conditional)"
        ax.set_title(label(name) + tag, loc="left", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        _date_axis(ax)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    fig.supylabel(YLABEL, fontsize=10)
    fig.suptitle("All models: 24 h-ahead forecasts (colour) vs actual demand (black), "
                 "12-25 Nov 2010", fontweight="bold")
    fig.tight_layout()
    return fig
