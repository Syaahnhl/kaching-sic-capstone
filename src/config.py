"""Shared paths and constants for the Kaching POS SIC Capstone prototype."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "kaching_analytics.db"

RANDOM_SEED = 42
START_DATE = "2026-05-01"
END_DATE = "2026-05-30"
TRAIN_END_DATE = "2026-05-23"   # 23 days train, 7 days blind test (24–30 Mei)
FORECAST_HORIZON_DAYS = 3
DEFAULT_SERVICE_LEVEL_Z = 1.65  # ~95% service level
DEFAULT_TARGET_MAPE = 15.0

FEATURE_COLS = [
    "menu_id_num",
    "day_of_week",
    "is_weekend",
    "is_payday_window",
    "qty_lag_1",
    "qty_lag_7",
    "rolling_mean_7d",
    "rolling_std_7d",
    "price_norm",
]

for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
