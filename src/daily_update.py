"""Download prices for every stock in batches and save them for the later steps."""
import time

import pandas as pd
import yfinance as yf

from common import code_from_symbol, load_stock_list
from config import (
    DOWNLOAD_PERIOD, FAILED_PATH, PRICE_CACHE_DAYS, PRICE_CACHE_PATH, PRICES_PATH, ensure_directories,
)

BATCH_SIZE = 100
PRICE_COLUMNS = ["code", "Date", "Open", "High", "Low", "Close", "Volume"]
# Stop rather than publish predictions built on a mostly failed download.
MIN_COVERAGE = 0.8


def download_batch(tickers: list[str], period: str = DOWNLOAD_PERIOD) -> pd.DataFrame:
    raw = yf.download(
        tickers, period=period, interval="1d", auto_adjust=True,
        progress=False, threads=8, group_by="ticker",
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    df = raw.stack(level=0, future_stack=True).reset_index()
    df.columns = [str(c) for c in df.columns]
    df["code"] = code_from_symbol(df["Ticker"])
    return df.dropna(subset=["Close"])[PRICE_COLUMNS]


def download_all(tickers: list[str]) -> pd.DataFrame:
    frames, remaining = [], list(tickers)
    for attempt in range(3):
        for i in range(0, len(remaining), BATCH_SIZE):
            batch = remaining[i:i + BATCH_SIZE]
            try:
                frames.append(download_batch(batch))
            except Exception as exc:
                print(f"[WARN] batch {i} failed: {type(exc).__name__} - {exc}")
        got = set(pd.concat(frames)["code"]) if frames else set()
        remaining = [t for t in remaining if t.split(".")[0] not in got]
        print(f"Attempt {attempt + 1}: {len(got)} stocks downloaded, {len(remaining)} missing")
        if not remaining:
            break
        time.sleep(15)
    if not frames:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    prices = pd.concat(frames, ignore_index=True)
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.tz_localize(None).dt.normalize()
    return prices.drop_duplicates(["code", "Date"], keep="last").sort_values(["code", "Date"])


def save_prices(prices: pd.DataFrame) -> None:
    prices = prices.reset_index(drop=True)
    prices.to_parquet(PRICES_PATH, index=False)
    # Sorted CSV, not parquet: git stores the daily difference in a few hundred KB.
    prices.groupby("code").tail(PRICE_CACHE_DAYS).to_csv(
        PRICE_CACHE_PATH, index=False, float_format="%.2f", date_format="%Y-%m-%d"
    )


def main():
    ensure_directories()
    stocks = load_stock_list()
    prices = download_all(stocks["ticker"].tolist())

    missing = stocks[~stocks["code"].isin(prices["code"])]
    coverage = 1 - len(missing) / len(stocks)
    print(f"Coverage: {coverage:.1%}")
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"Only {coverage:.0%} of stocks downloaded; keeping yesterday's data.")

    missing[["code", "ticker"]].assign(reason="download_failed").to_csv(
        FAILED_PATH, index=False, encoding="utf-8-sig"
    )
    save_prices(prices)
    print(f"Saved {len(prices)} price rows up to {prices['Date'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
