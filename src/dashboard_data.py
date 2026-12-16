"""Everything the dashboard reads. Supabase first when configured, repo files otherwise."""
import json

import pandas as pd
import yfinance as yf

import history
import supabase_store as store
from common import normalize_code
from config import BACKTEST_PATH, DAILY_ALL_PATH, METRICS_PATH, PRICE_CACHE_PATH


def predictions() -> pd.DataFrame:
    if not DAILY_ALL_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(DAILY_ALL_PATH, dtype={"code": str}, parse_dates=["Date"], encoding="utf-8-sig")
    df["code"] = df["code"].map(normalize_code)
    return df


def metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}


def backtest() -> pd.DataFrame:
    return pd.read_csv(BACKTEST_PATH, parse_dates=["Date"]) if BACKTEST_PATH.exists() else pd.DataFrame()


def price_cache() -> pd.DataFrame:
    if not PRICE_CACHE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(PRICE_CACHE_PATH, dtype={"code": str}, parse_dates=["Date"])


def live_prices(ticker: str) -> pd.DataFrame:
    """Two years from Yahoo. Raises when Yahoo is unavailable so failures are never cached."""
    df = yf.download(ticker, period="2y", auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def accuracy_by_day() -> pd.DataFrame:
    if store.can_read():
        try:
            df = store.read("accuracy_daily", {"select": "*", "order": "target_date"})
            if not df.empty:
                df["target_date"] = pd.to_datetime(df["target_date"])
                return df
        except Exception as exc:
            print(f"Supabase read failed, using repo files: {exc}")
    return history.accuracy_by_day(history.load())


def stock_history(ticker: str) -> pd.DataFrame:
    if store.can_read():
        try:
            df = store.read("predictions", {"select": "*", "symbol": f"eq.{ticker}", "order": "prediction_date"})
            if not df.empty:
                for col in history.DATES:
                    df[col] = pd.to_datetime(df[col])
                df["direction_correct"] = df["direction_correct"].astype("boolean")
                return df
        except Exception as exc:
            print(f"Supabase read failed, using repo files: {exc}")
    df = history.load()
    return df[df["symbol"] == ticker]
