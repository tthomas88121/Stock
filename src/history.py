"""Prediction history: monthly CSV files, plus Supabase when it is configured.

The files are always written first. With Supabase set up it becomes the full
archive, and only recent months stay in the repo as a fallback.
"""
import pandas as pd

import supabase_store as store
from common import code_from_symbol
from config import HISTORY_DIR

COLUMNS = [
    "symbol", "prediction_date", "target_date", "today_close", "predicted_close",
    "predicted_return", "predicted_direction", "actual_date", "actual_close",
    "actual_return", "actual_direction", "direction_correct",
]
KEY = ["symbol", "prediction_date"]
DATES = ["prediction_date", "target_date", "actual_date"]
KEEP_MONTHS = 3
SYNC_DAYS = 21  # re-sent every day, so a failed sync heals itself


def load() -> pd.DataFrame:
    files = sorted(HISTORY_DIR.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f, dtype={"direction_correct": "boolean"}) for f in files], ignore_index=True)
    for col in DATES:
        df[col] = pd.to_datetime(df[col])
    return df


def save(df: pd.DataFrame) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates(KEY, keep="last").sort_values(["prediction_date", "symbol"])
    for month, part in df.groupby(df["prediction_date"].dt.strftime("%Y-%m")):
        part[COLUMNS].to_csv(HISTORY_DIR / f"{month}.csv", index=False,
                             float_format="%.6g", date_format="%Y-%m-%d", lineterminator="\n")


def add_predictions(new: pd.DataFrame) -> None:
    old = load()
    save(pd.concat([old, new], ignore_index=True) if len(old) else new.reindex(columns=COLUMNS))


def evaluate(history: pd.DataFrame, prices: pd.DataFrame, max_gap_days: int = 15) -> pd.DataFrame:
    """Fill in the actual result for every prediction whose next trading day has closed.

    Uses the next day the stock really traded, so market holidays no longer
    leave a prediction waiting forever.
    """
    px = prices.sort_values(["code", "Date"])[["code", "Date", "Close"]].copy()
    by_code = px.groupby("code")
    px["next_date"] = by_code["Date"].shift(-1)
    px["next_ret"] = by_code["Close"].shift(-1) / px["Close"] - 1

    df = history.copy()
    df["code"] = code_from_symbol(df["symbol"])
    df = df.merge(px.drop(columns="Close"), how="left",
                  left_on=["code", "prediction_date"], right_on=["code", "Date"])
    ready = (df["actual_close"].isna() & df["next_ret"].notna()
             & ((df["next_date"] - df["prediction_date"]).dt.days <= max_gap_days))
    df.loc[ready, "actual_date"] = df["next_date"]
    df.loc[ready, "actual_return"] = df["next_ret"]
    # Same price basis as today_close, even if a dividend was adjusted since.
    df.loc[ready, "actual_close"] = df["today_close"] * (1 + df["next_ret"])
    print(f"Evaluated {int(ready.sum())} predictions, {int(df['actual_close'].isna().sum())} still open")
    return score_direction(df)[COLUMNS]


def score_direction(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    done = df["actual_return"].notna()
    df["actual_direction"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[done & (df["actual_return"] > 0), "actual_direction"] = "UP"
    df.loc[done & (df["actual_return"] < 0), "actual_direction"] = "DOWN"
    df.loc[done & (df["actual_return"] == 0), "actual_direction"] = "FLAT"
    correct = (df["predicted_direction"] == df["actual_direction"]).astype("boolean")
    # An unchanged price is neither right nor wrong.
    df["direction_correct"] = correct.mask(~done | (df["actual_direction"] == "FLAT"))
    return df


def sync() -> None:
    """Copy recent rows to Supabase, then drop old months it already holds."""
    if not store.can_write():
        print("Supabase is not configured; history stays in the repo.")
        return
    df = load()
    if df.empty:
        return
    store.upsert(df[df["prediction_date"] >= df["prediction_date"].max() - pd.Timedelta(days=SYNC_DAYS)])

    months = df["prediction_date"].dt.strftime("%Y-%m")
    every_month = sorted(months.unique())
    for month in every_month:
        part = df[months == month]
        end = (pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        if store.count(f"{month}-01", end) < len(part):
            store.upsert(part)  # first run, or a long outage: fill the gap
        if month in every_month[-KEEP_MONTHS:]:
            continue
        # Delete the repo copy only once Supabase is confirmed to hold every row.
        if store.count(f"{month}-01", end) >= len(part):
            (HISTORY_DIR / f"{month}.csv").unlink()
            print(f"{month}: {len(part)} rows are in Supabase, removed the repo copy")
        else:
            print(f"{month}: upload incomplete, keeping the repo copy")


def accuracy_by_day(df: pd.DataFrame) -> pd.DataFrame:
    """Same shape as the accuracy_daily view in Supabase."""
    df = df.dropna(subset=["actual_close"]).copy()
    df["mae"] = (df["predicted_close"] - df["actual_close"]).abs()
    df["mape"] = df["mae"] / df["actual_close"].where(df["actual_close"] != 0)
    df["correct"] = df["direction_correct"].astype("Float64")
    return df.groupby("target_date").agg(
        evaluated=("mae", "size"), directional=("correct", "count"), correct=("correct", "sum"),
        mae=("mae", "mean"), mape=("mape", "mean"),
    ).reset_index()
