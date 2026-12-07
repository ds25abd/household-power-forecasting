"""Part 1: data preparation, exploratory analysis and stationarity tests.

Usage:  python scripts/run_eda.py
Outputs: outputs/figures/01-09_*.png and outputs/metrics/*.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg
from household_power import data, eda
from household_power import plotting as pl


def main() -> None:
    cfg.ensure_dirs()

    # --- Load, check missing values, resample -----------------------------
    minute = data.load_raw_minute_data()
    missing = data.missing_value_summary(minute)
    missing.to_csv(cfg.METRICS_DIR / "missing_values_minute.csv")
    print("Rows:", missing.attrs["n_rows"], "expected timestamps:",
          missing.attrs["n_expected_timestamps"])
    print(missing)

    raw_hourly = data.resample_hourly(data.add_unmetered_power(minute))
    gaps = data.missing_runs(raw_hourly[cfg.TARGET])
    gaps.to_csv(cfg.METRICS_DIR / "missing_hour_gaps.csv", index=False)
    print("\nEmpty hours:", int(raw_hourly[cfg.TARGET].isna().sum()),
          "in", len(gaps), "gaps; longest:\n", gaps.head(6))

    hourly = data.load_hourly_data(rebuild=True)
    y = hourly[cfg.TARGET]
    test_start = y.index[-cfg.TEST_STEPS]
    print("\nHourly data:", hourly.shape, y.index.min(), "->", y.index.max())
    print("Imputed hours:", int(hourly["imputed"].sum()))

    stats = eda.summary_statistics(hourly)
    stats.to_csv(cfg.METRICS_DIR / "summary_statistics_hourly.csv")
    print(stats.round(3))

    # --- EDA figures ------------------------------------------------------
    pl.save(pl.plot_missing(eda.daily_missing_minutes(minute)), "01_missing_data.png")
    pl.save(pl.plot_series_overview(y, test_start), "02_series_overview.png")
    profiles = eda.seasonal_profiles(y)
    pl.save(pl.plot_seasonal_profiles(profiles), "03_seasonal_profiles.png")
    pl.save(pl.plot_heatmap(profiles["hour_x_dow"]), "04_hour_weekday_heatmap.png")

    window = y.loc[:test_start].iloc[-8 * cfg.WEEKLY_PERIOD - 1:-1]
    pl.save(pl.plot_mstl(eda.mstl_decomposition(window),
                         "MSTL decomposition - last 8 weeks before the test period"),
            "05_mstl_decomposition.png")
    pl.save(pl.plot_annual_stl(eda.annual_decomposition(y)), "06_annual_stl.png")
    pl.save(pl.plot_correlation(hourly), "07_correlation_matrix.png")

    # --- Stationarity -----------------------------------------------------
    y_train = y.iloc[:-cfg.TEST_STEPS]
    sarima_window = y_train.iloc[-cfg.SARIMA_TRAIN_DAYS * 24:]
    full_tab = eda.stationarity_table(y_train).assign(sample="full training set")
    win_tab = eda.stationarity_table(sarima_window).assign(
        sample=f"last {cfg.SARIMA_TRAIN_DAYS} days (SARIMA window)")
    tab = full_tab._append(win_tab, ignore_index=True)
    tab.to_csv(cfg.METRICS_DIR / "stationarity_tests.csv", index=False)
    print("\n", tab[["sample", "series", "ADF_stat", "ADF_p", "KPSS_stat",
                     "KPSS_p", "verdict"]].round(4).to_string())

    pl.save(pl.plot_acf_pacf_grid(eda.transformations(sarima_window)),
            "08_acf_pacf_transformations.png")


if __name__ == "__main__":
    main()
