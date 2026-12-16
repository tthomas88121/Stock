from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

STOCK_LIST_PATH = BASE_DIR / "stock_list.csv"

# Rebuilt on every run, never committed.
PRICES_PATH = DATA_DIR / "processed" / "prices.parquet"
MODEL_PATH = BASE_DIR / "models" / "ranker.joblib"

# Committed by the daily job and read by the dashboard.
PRICE_CACHE_PATH = OUTPUT_DIR / "price_cache.csv"
DAILY_ALL_PATH = OUTPUT_DIR / "daily_all_predictions.csv"
TOP_PATH = OUTPUT_DIR / "top_candidates.csv"
FAILED_PATH = OUTPUT_DIR / "failed_symbols.csv"
BACKTEST_PATH = OUTPUT_DIR / "backtest_daily.csv"
METRICS_PATH = DATA_DIR / "model_metrics.json"
# One file per month, so each daily commit stays small.
HISTORY_DIR = DATA_DIR / "predictions"

DOWNLOAD_PERIOD = "3y"
PRICE_CACHE_DAYS = 100


def ensure_directories():
    for path in (PRICES_PATH.parent, MODEL_PATH.parent, HISTORY_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
