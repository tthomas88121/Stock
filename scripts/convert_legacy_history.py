"""One-off: turn the two old history CSVs into data/predictions/<month>.csv.

Results are recalculated from today's prices where possible, which repairs old
rows whose prices were distorted by dividends or splits, and rows that were
stuck waiting on a market holiday.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import history
from config import PRICES_PATH

NAMES = {
    "Prediction Date": "prediction_date", "Target Date": "target_date", "Symbol": "symbol",
    "Today Close": "today_close", "Pred Close": "predicted_close", "Pred Return": "predicted_return",
    "Pred Dir": "predicted_direction", "Actual Date": "actual_date", "Actual Close": "actual_close",
    "Actual Return": "actual_return",
}


def read(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / name, encoding="utf-8-sig").rename(columns=NAMES)
    for col in history.DATES:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df.drop_duplicates(history.KEY, keep="last")


def main():
    old, results = read("predictions_history.csv"), read("prediction_evaluation.csv")
    df = old.reindex(columns=history.COLUMNS).astype({"actual_date": "datetime64[ns]", "actual_close": float, "actual_return": float})
    df = history.evaluate(df, pd.read_parquet(PRICES_PATH))
    actual = ["actual_date", "actual_close", "actual_return"]
    kept = df[history.KEY].merge(results[history.KEY + actual], on=history.KEY, how="left")
    for col in actual:
        df[col] = df[col].fillna(kept[col])
    history.save(history.score_direction(df))
    back = history.load()
    print(f"{len(old)} old rows, {len(back)} converted, {back['actual_close'].notna().sum()} with results")
    assert len(back) == len(old)


if __name__ == "__main__":
    main()
