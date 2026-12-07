"""Build the hourly dataset and the XGBoost feature table (data/processed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg  # noqa: E402
from household_power.data import load_hourly_data  # noqa: E402
from household_power.features import make_feature_table  # noqa: E402

if __name__ == "__main__":
    hourly = load_hourly_data(rebuild=True)
    table = make_feature_table(hourly)
    path = cfg.PROCESSED_DIR / "feature_table.csv"
    table.to_csv(path)
    print(f"hourly {hourly.shape} -> features {table.shape} saved to {path}")
