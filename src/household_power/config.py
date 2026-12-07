"""Central configuration: paths, constants and modelling settings.

Every other module imports its settings from here so that a change (for
example a different test length) only has to be made in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

ALL_DIRS = [RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIGURE_DIR, FORECAST_DIR,
            METRICS_DIR, MODEL_DIR]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
ZIP_PATH = RAW_DIR / "household_power_consumption.zip"
TXT_PATH = RAW_DIR / "household_power_consumption.txt"
HOURLY_PATH = PROCESSED_DIR / "household_power_hourly.csv"

TARGET = "Global_active_power"
MEASURED_COLS = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUBMETER_COLS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# Gaps of up to this many hours are filled by linear interpolation; longer
# gaps are filled with the value from the same hour one week earlier.
SHORT_GAP_HOURS = 3

# ---------------------------------------------------------------------------
# Forecasting problem
# ---------------------------------------------------------------------------
DAILY_PERIOD = 24          # hours in a day
WEEKLY_PERIOD = 168        # hours in a week
HORIZON = 24               # forecast 24 hours ahead
TEST_DAYS = 14             # final 14 days are the test period
VAL_DAYS = 14              # 14 days before the test period used for tuning
TEST_STEPS = TEST_DAYS * DAILY_PERIOD
VAL_STEPS = VAL_DAYS * DAILY_PERIOD

# ---------------------------------------------------------------------------
# SARIMA / SARIMAX
# ---------------------------------------------------------------------------
# The order search is run on the most recent SARIMA_TRAIN_DAYS of the
# training data; a full 4-year hourly series makes 147 seasonal fits
# computationally impractical (see README, "Design decisions").
SARIMA_TRAIN_DAYS = 42
P_RANGE = range(0, 7)      # p = 0..6
D_RANGE = range(0, 3)      # d = 0..2
Q_RANGE = range(0, 7)      # q = 0..6
SEASONAL_CANDIDATES = [(0, 1, 1), (1, 1, 0), (1, 1, 1)]   # (P, D, Q), s = 24
SARIMA_MAXITER = 200       # seasonal fits (slow: several minutes each)
STAGE1_MAXITER = 200       # non-seasonal grid fits (fast)
CI_ALPHA = 0.05            # 95 % prediction intervals

# ---------------------------------------------------------------------------
# Feature-based model
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
XGB_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    tree_method="hist",
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
# Configurations tried on the validation block (best validation MAE wins).
XGB_GRID = [
    {"max_depth": d, "objective": obj}
    for d in (4, 7)
    for obj in ("reg:squarederror", "reg:absoluteerror")
]

# ---------------------------------------------------------------------------
# Foundation models
# ---------------------------------------------------------------------------
CHRONOS_BOLT_MODEL = "amazon/chronos-bolt-small"
CHRONOS2_MODEL = "amazon/chronos-2"
CHRONOS_CONTEXT = 2048     # hours of history given to the model
QUANTILES = [0.1, 0.5, 0.9]


def ensure_dirs() -> None:
    """Create every output/data directory used by the project."""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)
