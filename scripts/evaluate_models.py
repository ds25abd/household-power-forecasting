"""Re-evaluate saved forecasts (outputs/forecasts/all_forecasts.csv) without refitting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from household_power import config as cfg, data, evaluation as ev  # noqa: E402

if __name__ == "__main__":
    fc = pd.read_csv(cfg.FORECAST_DIR / "all_forecasts.csv", index_col=0, parse_dates=True)
    fc = fc.drop(columns=["sarimax", "foundation_model"], errors="ignore")  # aliases
    y_train, _ = data.train_test_split(data.load_hourly_data()[cfg.TARGET])
    print(ev.evaluate_forecasts(fc, y_train).round(3).to_string(index=False))
