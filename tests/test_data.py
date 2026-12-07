import numpy as np
import pandas as pd
import pytest

from household_power import config as cfg
from household_power import data


def test_fill_missing_hours_short_and_long_gaps():
    idx = pd.date_range("2010-01-01", periods=24 * 21, freq="h")
    y = pd.Series(np.tile(np.arange(24, dtype=float), 21), index=idx)
    df = pd.DataFrame({cfg.TARGET: y, "n_valid_minutes": 60})
    df.iloc[200:202, 0] = np.nan            # 2-hour gap -> interpolation
    df.iloc[400:460, 0] = np.nan            # 60-hour gap -> same hour last week
    out = data.fill_missing_hours(df)
    assert not out[cfg.TARGET].isna().any()
    assert out["imputed"].sum() == 62
    assert np.allclose(out[cfg.TARGET].iloc[400:460], y.iloc[400:460])


@pytest.mark.skipif(not cfg.HOURLY_PATH.exists(), reason="run the pipeline first")
def test_processed_dataset_has_no_missing_target_and_whole_days():
    hourly = data.load_hourly_data()
    assert not hourly[cfg.TARGET].isna().any()
    assert hourly.index[0].hour == 0 and hourly.index[-1].hour == 23
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
