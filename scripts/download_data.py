"""Download and unzip the UCI dataset into data/raw (skipped if present)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg  # noqa: E402
from household_power.data import download_data  # noqa: E402

if __name__ == "__main__":
    download_data()
    print("Raw data at", cfg.TXT_PATH)
