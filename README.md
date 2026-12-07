# Household Power Consumption Forecasting

A reproducible time-series forecasting pipeline for short-term household electricity demand, comparing
simple benchmarks, SARIMA/SARIMAX, a feature-based XGBoost model and zero-shot time-series foundation
models (Chronos-Bolt and Chronos-2).

The project uses the **UCI Individual Household Electric Power Consumption** dataset: one-minute
measurements from a single house in Sceaux, France, from December 2006 to November 2010.

## Project aim

Forecast household global active power 24 hours ahead and test whether more complex models improve on
simple benchmark methods. The questions addressed are:

1. How well do simple benchmark models forecast household electricity demand?
2. Does a SARIMAX model improve on the benchmark forecasts?
3. Do additional measured variables and time-based features improve forecast accuracy?
4. Does a feature-based machine-learning model improve performance?
5. Does a time-series foundation model provide additional benefit?
6. Which model would be most suitable for practical household energy forecasting?

## Dataset

Source: <https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip>

| Variable | Unit | Description |
|---|---|---|
| `Global_active_power` | kW | **target**: household active power |
| `Global_reactive_power` | kW | reactive power |
| `Voltage` | V | mean voltage |
| `Global_intensity` | A | current intensity |
| `Sub_metering_1` | Wh | kitchen (dishwasher, oven, microwave) |
| `Sub_metering_2` | Wh | laundry room (washing machine, dryer, fridge, light) |
| `Sub_metering_3` | Wh | electric water heater and air conditioner |
| `Sub_metering_rest` | Wh | *derived*: active energy not covered by the three sub-meters |

The raw data has 2,075,259 rows with a complete minute grid. 1.25% of the measurements are missing (coded `?`), in
the same rows for every variable.

## Forecasting task

| Item | Choice |
|---|---|
| Target | hourly mean `Global_active_power` (kW = kWh per hour) |
| Horizon | 24 hours |
| Forecast origins | every midnight of the test period: **14 rolling origins** |
| Test period | final 14 days: 2010-11-12 00:00 to 2010-11-25 23:00 (336 hours) |
| Validation period | the 14 days before the test (XGBoost early stopping and feature-set choice only) |
| Training data | everything earlier (SARIMA uses the last 42 days of it, see below) |
| Metrics | MAE, RMSE, MASE, Bias, prediction-interval coverage, Diebold-Mariano test vs the best benchmark |

At each origin a model may only use data observed before midnight. Models are **not** refitted at each
origin. SARIMA parameters stay fixed and the Kalman filter is updated with the new observations.
XGBoost features are computed from data before the origin. Chronos receives the most recent 2048 hours
as context.

## Models

| Family | Models |
|---|---|
| Benchmarks | mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168), drift |
| SARIMA(X) | SARIMA (target only), SARIMAX + calendar terms, SARIMAX + measured variables lagged 24 h, SARIMAX + same-hour measured variables (*conditional*) |
| Feature-based | XGBoost, with an ablation over calendar / lag / rolling / measured-variable feature groups, plus a *conditional* variant |
| Foundation | Chronos-Bolt-small (zero-shot, target only), Chronos-2 (zero-shot, target only), Chronos-2 with past and known-future covariates |

## Design decisions

* **Missing data.** Hours with no valid minutes (421 hours in 8 gaps, the longest 119 h) are filled by
  linear interpolation when the gap is 3 hours or shorter. Longer gaps take the value from the same hour one
  week earlier, which keeps the daily and weekly shape. No imputed hours fall in the validation or test
  periods. An `imputed` flag is kept.
* **SARIMA order search.** The assignment requires looping over p = 0..6, d = 0..2 and q = 0..6. A single
  SARIMA fit with a 24-hour seasonal component takes several minutes on a CPU, so 147 seasonal fits on four
  years of hourly data are impractical. The search is therefore done in two stages on the last 42 days of
  training data:
  1. All 147 ARIMA(p,d,q) models are fitted to the seasonally differenced series (1 - B^24)y. Seasonal
     differencing is justified by the ACF and the stationarity tests (notebook 02).
  2. The two best converged orders are refitted with seasonal terms (P,1,Q)_24 for (P,Q) in
     {(0,1), (1,0), (1,1)}, and the lowest AIC is selected. Seasonal fits use up to 200 L-BFGS iterations with
     warm restarts; every stage-2 and final SARIMAX fit converged.
* **Rolling-origin evaluation** gives 14 genuine 24-hour-ahead forecasts instead of one 336-step forecast. This
  matches the 24-hour horizon and makes the error statistics less dependent on a single day.
* **Data leakage.** Every genuine feature is known at the forecast origin: target lags are at least 24 h, and
  rolling windows end 24 h before the target hour. Measured variables are used only with a 24 h lag. Models
  that use same-hour `Global_intensity`, `Voltage` or `Global_reactive_power` from the test set are labelled
  **conditional** and kept separate. These values are not known in real time, and `Global_intensity` is
  almost a rescaled copy of the target.
* **No test-set tuning.** XGBoost hyperparameters (depth and loss) and the feature set are chosen on the
  validation block.

## Results

The full table is in `outputs/metrics/model_comparison.csv`. Every model is scored on the same 336 test
hours.

| Model | Family | Type | MAE | RMSE | MASE | Bias | Skill vs best benchmark | DM p-value | Interval coverage |
|---|---|---|---|---|---|---|---|---|---|
| `mean` | benchmark | genuine | 0.678 | 0.838 | 1.061 | -0.097 | -18.3% | 0.949 |  |
| `naive` | benchmark | genuine | 0.809 | 1.094 | 1.266 | -0.627 | -41.1% | 0.001 |  |
| `drift` | benchmark | genuine | 0.810 | 1.095 | 1.266 | -0.628 | -41.2% | 0.001 |  |
| `seasonal_naive_daily` | benchmark | genuine | 0.585 | 0.906 | 0.915 | 0.017 | -2.0% | 0.529 |  |
| **seasonal_naive_weekly** | benchmark | genuine | 0.573 | 0.832 | 0.897 | 0.063 | 0.0% |  |  |
| `sarima` | SARIMA(X) | genuine | 0.435 | 0.643 | 0.681 | -0.024 | 24.1% | 0.039 | 0.96 (95%) |
| `sarimax_calendar` | SARIMA(X) | genuine | 0.422 | 0.625 | 0.660 | -0.062 | 26.5% | 0.023 | 0.97 (95%) |
| `sarimax_exog_lag24` | SARIMA(X) | genuine | 0.437 | 0.643 | 0.683 | -0.036 | 23.9% | 0.040 | 0.96 (95%) |
| `feature_model` | feature-based | genuine | 0.424 | 0.625 | 0.664 | 0.005 | 26.0% | 0.008 |  |
| `chronos_bolt` | foundation | genuine | 0.422 | 0.638 | 0.660 | -0.059 | 26.4% | 0.018 | 0.79 (80%) |
| `chronos2` | foundation | genuine | 0.402 | 0.609 | 0.630 | -0.063 | 29.8% | 0.006 | 0.72 (80%) |
| `chronos2_cov` | foundation | genuine | 0.397 | 0.595 | 0.621 | -0.026 | 30.8% | 0.007 | 0.74 (80%) |
| `sarimax_exog_conditional` | SARIMA(X) | conditional | 0.016 | 0.027 | 0.025 | 0.002 | 97.2% | 0.000 | 0.97 (95%) |
| `feature_model_conditional` | feature-based | conditional | 0.016 | 0.045 | 0.025 | 0.000 | 97.2% | 0.000 |  |

The strongest benchmark is the **weekly seasonal naive** forecast (MASE 0.90). Skill is the MAE reduction relative to it. The DM p-value is the Diebold-Mariano test against it. Conditional models use realised same-hour measured variables, so they are not genuine forecasts and are shown only to quantify leakage.

SARIMA order selected by AIC: **SARIMA(5,0,4)(1,1,1)<sub>24</sub>**. The XGBoost feature set selected on validation data is calendar + lags + rolling.

![Model comparison](outputs/figures/20_model_comparison_mase.png)

![All model forecasts](outputs/figures/21_all_model_forecasts.png)

## Repository structure

```text
electricity-forecasting/
├── README.md
├── requirements.txt
├── environment.yml
├── data/                      # raw/, interim/, processed/ - created by the pipeline, not committed
├── notebooks/
│   ├── 01_data_download_and_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_benchmark_models.ipynb
│   ├── 04_sarimax_models.ipynb
│   ├── 05_feature_based_models.ipynb
│   ├── 06_foundation_model.ipynb
│   └── 07_model_comparison.ipynb
├── src/household_power/
│   ├── config.py              # paths, horizon, split, model settings
│   ├── data.py                # download, parsing, missing values, resampling
│   ├── eda.py                 # profiles, decomposition, ADF/KPSS
│   ├── features.py            # calendar, lag, rolling, measured-variable features
│   ├── evaluation.py          # MAE, RMSE, MASE, Bias, coverage, Diebold-Mariano
│   ├── plotting.py            # every figure in the report
│   ├── pipeline.py            # end-to-end orchestration with caching
│   └── models/
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   ├── download_data.py
│   ├── make_features.py
│   ├── run_eda.py             # Part 1
│   ├── run_pipeline.py        # everything
│   └── evaluate_models.py
├── outputs/
│   ├── figures/               # 01-08 EDA, 10-21 modelling
│   ├── forecasts/             # all_forecasts.csv, prediction_intervals.csv, per-model CSVs
│   ├── metrics/               # model_comparison.csv, stationarity_tests.csv, AIC grids, ...
│   └── model_objects/         # SARIMAX summaries/parameters, XGBoost model
└── tests/
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Tested with Python 3.10, pandas 2.3, statsmodels 0.15, xgboost 3.2, torch 2.7 (CPU) and
chronos-forecasting 3.0. No GPU or API key is needed. The Chronos weights (about 0.5 GB) are downloaded
from Hugging Face on first use.

## Running the pipeline

```bash
python scripts/run_pipeline.py                      # EDA + all models; reuses cached forecasts
python scripts/run_pipeline.py --refit              # refit every model (~30-40 min on CPU)
python scripts/run_pipeline.py --refit --refit-sarima-search   # also redo the AIC search (~10 min more)
pytest                                              # unit tests
```

The pipeline:

1. downloads the dataset if needed;
2. parses the timestamp from `Date` and `Time`;
3. handles missing values;
4. resamples to hourly means;
5. runs the EDA and stationarity tests (figures 01-08);
6. builds calendar, lag, rolling and measured-variable features;
7. splits the data into train / validation / test;
8. fits the benchmarks, SARIMA(X), XGBoost and Chronos models;
9. evaluates every forecast and saves the forecasts, metrics and figures 10-21.

Each model family caches its test forecasts in `outputs/forecasts/`, so a plain run takes about 2 minutes and
`--refit` repeats everything from scratch. The notebooks call the same functions, so they show exactly the
numbers in `outputs/`.

## Outputs

| File | Content |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | actual values and every model's point forecast; `sarimax` (= SARIMAX + calendar) and `foundation_model` (= Chronos-2 + covariates) are included as the template column names |
| `outputs/forecasts/prediction_intervals.csv` | SARIMAX 95% and Chronos 80% intervals |
| `outputs/metrics/model_comparison.csv` | MAE, RMSE, MASE, Bias, coverage, skill and DM test per model |
| `outputs/metrics/stationarity_tests.csv` | ADF and KPSS for level and differenced series |
| `outputs/metrics/sarima_stage1_grid_aic.csv` | AIC of all 147 (p,d,q) combinations |
| `outputs/metrics/sarima_stage2_seasonal_aic.csv` | seasonal refits |
| `outputs/metrics/sarimax_fit_summary.csv` | AIC/BIC and Ljung-Box p-values of each variant |
| `outputs/metrics/feature_ablation.csv` | XGBoost validation/test error per feature set |
| `outputs/metrics/feature_group_importance.csv` | grouped permutation importance |
| `outputs/figures/` | all figures used in the report |

## Tests

```bash
pytest
```

The tests check that forecast lengths match the test period, that metrics are zero for a perfect forecast
and that MASE equals 1 at the scaling error. They also check that lag, rolling and previous-day features are
unchanged when the forecast day's target and measured values are altered (no leakage), that rolling
benchmarks only use data before each origin, and that the processed dataset has no missing target values.

## References

* Hyndman, R.J. and Athanasopoulos, G. (2021) *Forecasting: Principles and Practice*, 3rd edn. OTexts.
* Hyndman, R.J. and Koehler, A.B. (2006) 'Another look at measures of forecast accuracy', *International Journal of Forecasting*, 22(4), pp. 679-688.
* Diebold, F.X. and Mariano, R.S. (1995) 'Comparing predictive accuracy', *Journal of Business & Economic Statistics*, 13(3), pp. 253-263.
* Harvey, D., Leybourne, S. and Newbold, P. (1997) 'Testing the equality of prediction mean squared errors', *International Journal of Forecasting*, 13(2), pp. 281-291.
* Chen, T. and Guestrin, C. (2016) 'XGBoost: A scalable tree boosting system', *Proc. KDD*, pp. 785-794.
* Ansari, A.F. et al. (2024) 'Chronos: Learning the language of time series', *Transactions on Machine Learning Research*.
* Ansari, A.F. et al. (2025) 'Chronos-2: From univariate to universal forecasting', arXiv:2510.15821.
* Bandara, K., Hyndman, R.J. and Bergmeir, C. (2021) 'MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns', arXiv:2107.13462.
* Hebrail, G. and Berard, A. (2006) *Individual Household Electric Power Consumption* [dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C58K54>
