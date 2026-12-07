"""Download, load, clean and resample the UCI household power data."""

from __future__ import annotations

import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import config as cfg


def download_data(force: bool = False) -> None:
    """Download and unzip the UCI dataset into ``data/raw`` if not present."""
    cfg.ensure_dirs()
    if cfg.TXT_PATH.exists() and not force:
        return
    if not cfg.ZIP_PATH.exists() or force:
        print(f"Downloading {cfg.DATA_URL}")
        urllib.request.urlretrieve(cfg.DATA_URL, cfg.ZIP_PATH)
    with ZipFile(cfg.ZIP_PATH) as zf:
        zf.extractall(cfg.RAW_DIR)


def load_raw_minute_data() -> pd.DataFrame:
    """Load the one-minute data with a proper DatetimeIndex.

    Missing measurements are coded as '?' in the raw file, so they are read
    as NaN. Date and Time are combined into a single timestamp index.
    """
    download_data()
    df = pd.read_csv(cfg.TXT_PATH, sep=";", na_values="?", low_memory=False)
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"],
                              format="%d/%m/%Y %H:%M:%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).astype(float).sort_index()
    return df


def missing_value_summary(minute: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column (minute data).

    Also checks that the timestamp grid itself is complete, i.e. that the
    gaps are in the measurements and not in the calendar.
    """
    full_index = pd.date_range(minute.index.min(), minute.index.max(), freq="min")
    summary = pd.DataFrame({
        "n_missing": minute.isna().sum(),
        "pct_missing": 100 * minute.isna().mean(),
    })
    summary.attrs["n_rows"] = len(minute)
    summary.attrs["n_expected_timestamps"] = len(full_index)
    return summary


def missing_runs(series: pd.Series) -> pd.DataFrame:
    """Return the start, end and length of every run of consecutive NaNs."""
    is_na = series.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    runs = (series[is_na].groupby(run_id[is_na])
            .apply(lambda s: pd.Series({"start": s.index[0],
                                        "end": s.index[-1],
                                        "length": len(s)}))
            .unstack())
    return runs.sort_values("length", ascending=False).reset_index(drop=True)


def add_unmetered_power(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the energy not covered by the three sub-meters.

    Global_active_power (kW) * 1000 / 60 gives watt-hours per minute, the same
    unit as the sub-meters, so the remainder is the 'other appliances' load.
    """
    out = df.copy()
    out["Sub_metering_rest"] = (out[cfg.TARGET] * 1000 / 60
                                - out[cfg.SUBMETER_COLS].sum(axis=1, min_count=3))
    return out


def resample_hourly(minute: pd.DataFrame) -> pd.DataFrame:
    """Average the minute data to hourly means.

    The hourly mean of kW equals the energy used in that hour in kWh. The
    number of valid minutes is kept so that sparse hours can be inspected.
    """
    hourly = minute.resample("h").mean()
    hourly["n_valid_minutes"] = minute[cfg.TARGET].resample("h").count()
    return hourly


def fill_missing_hours(hourly: pd.DataFrame,
                       short_gap: int = cfg.SHORT_GAP_HOURS) -> pd.DataFrame:
    """Impute hours with no valid minutes.

    * gaps of <= ``short_gap`` hours: linear interpolation in time;
    * longer gaps (e.g. multi-day outages): the value from the same hour one
      week earlier, which preserves the daily and weekly shape instead of
      drawing a flat line through several days.

    A boolean column ``imputed`` records which hours were filled.
    """
    out = hourly.copy()
    value_cols = [c for c in out.columns if c != "n_valid_minutes"]
    out["imputed"] = out[cfg.TARGET].isna()

    # Linear interpolation only inside short gaps.
    is_na = out[cfg.TARGET].isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    short = is_na & (run_len <= short_gap)
    interp = out[value_cols].interpolate("time", limit_area="inside")
    out.loc[short, value_cols] = interp.loc[short, value_cols]

    # Seasonal (one-week-back) fill for the remaining long gaps; repeated in
    # case a gap is longer than a week.
    for _ in range(10):
        remaining = out[cfg.TARGET].isna()
        if not remaining.any():
            break
        lagged = out[value_cols].shift(cfg.WEEKLY_PERIOD)
        out.loc[remaining, value_cols] = lagged.loc[remaining, value_cols]

    out[value_cols] = out[value_cols].bfill()   # first week, if needed
    return out


def trim_to_complete_days(hourly: pd.DataFrame) -> pd.DataFrame:
    """Keep whole days only (00:00-23:00) so forecast origins are midnights."""
    first = hourly.index[0].normalize() + pd.Timedelta(days=1)
    if hourly.index[0] == hourly.index[0].normalize():
        first = hourly.index[0]
    last_day = hourly.index[-1].normalize()
    if hourly.index[-1].hour != 23:
        last_day -= pd.Timedelta(days=1)
    last = last_day + pd.Timedelta(hours=23)
    # Also drop the final partial hour (the file ends at 21:02).
    return hourly.loc[first:last]


def build_hourly_dataset(minute: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full preprocessing: minute data -> clean hourly data with no NaNs."""
    if minute is None:
        minute = load_raw_minute_data()
    minute = add_unmetered_power(minute)
    hourly = resample_hourly(minute)
    hourly = trim_to_complete_days(hourly)
    hourly = fill_missing_hours(hourly)
    hourly.index.freq = "h"
    return hourly


def load_hourly_data(rebuild: bool = False) -> pd.DataFrame:
    """Load the processed hourly dataset, building and caching it if needed."""
    cfg.ensure_dirs()
    if cfg.HOURLY_PATH.exists() and not rebuild:
        hourly = pd.read_csv(cfg.HOURLY_PATH, index_col=0, parse_dates=True)
        hourly.index.freq = "h"
        return hourly
    hourly = build_hourly_dataset()
    hourly.to_csv(cfg.HOURLY_PATH)
    return hourly


def train_test_split(series: pd.Series | pd.DataFrame,
                     test_steps: int = cfg.TEST_STEPS):
    """Chronological split: everything before the last ``test_steps`` is train."""
    return series.iloc[:-test_steps], series.iloc[-test_steps:]


def forecast_origins(test_index: pd.DatetimeIndex,
                     horizon: int = cfg.HORIZON) -> list[pd.Timestamp]:
    """Daily forecast origins (midnights) covering the test period."""
    return list(test_index[::horizon])


if __name__ == "__main__":
    h = load_hourly_data(rebuild=True)
    print(h.shape, h.index.min(), h.index.max(), int(h["imputed"].sum()))
    print(np.round(h.describe().T, 3))
