"""Single source of truth for feature engineering.

Training, daily prediction, the backtest and the dashboard all import this
module, so a feature can never be calculated two different ways.

Every feature on a row uses only data up to and including that row's date.
Only the target columns look ahead.
"""
import numpy as np
import pandas as pd

BASE_FEATURES = [
    "MA5_gap", "MA20_gap", "MA60_gap", "MA20_slope", "MA60_slope",
    "RSI14", "RSI_Trend",
    "Return_1d", "Return_3d", "Return_5d", "Return_10d", "Return_20d", "Return_60d",
    "Vol_5d", "Vol_20d", "Vol_ratio",
    "Vol_Change", "Volume_ratio", "Log_turnover",
    "High_20d", "High_60d", "Low_20d",
]
# Need Open/High/Low as well as Close.
CANDLE_FEATURES = ["Range", "Close_pos", "Overnight", "Intraday", "Range_10d"]
# How the whole market moved, and where this stock ranks within it that day.
MARKET_FEATURES = ["Mkt_1d", "Mkt_5d", "Mkt_20d", "Mkt_breadth"]
RANK_FEATURES = [
    "Rank_Return_1d", "Rank_Return_5d", "Rank_Return_20d",
    "Rank_Vol_20d", "Rank_Volume_ratio", "Rank_Intraday", "Rank_Close_pos",
]
FEATURE_COLUMNS = BASE_FEATURES + CANDLE_FEATURES + MARKET_FEATURES + RANK_FEATURES

# Taiwan limits daily moves to 10%, so anything bigger is a listing-day or
# corporate-action artefact and must not be learned from.
MAX_VALID_MOVE = 0.105


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rsi = 100 * gain / (gain + loss)
    # No movement at all in the window: neutral.
    return rsi.where((gain + loss) != 0, 50.0).where(gain.notna())


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Per-stock indicators. `df` holds one stock, sorted by Date."""
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"].astype(float)
    ret = close.pct_change(fill_method=None)

    df["MA5"] = close.rolling(5).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    for w in (5, 20, 60):
        df[f"MA{w}_gap"] = close / df[f"MA{w}"] - 1
    df["MA20_slope"] = df["MA20"].pct_change(fill_method=None)
    df["MA60_slope"] = df["MA60"].pct_change(fill_method=None)

    df["RSI14"] = calculate_rsi(close)
    df["RSI_Trend"] = df["RSI14"].diff()

    for w in (1, 3, 5, 10, 20, 60):
        df[f"Return_{w}d"] = close.pct_change(w, fill_method=None)

    df["Vol_5d"] = ret.rolling(5).std()
    df["Vol_20d"] = ret.rolling(20).std()
    df["Vol_ratio"] = df["Vol_5d"] / df["Vol_20d"]

    df["Vol_Change"] = volume.pct_change(fill_method=None).clip(-1, 10)
    df["Volume_ratio"] = volume / volume.rolling(20).mean()
    df["Log_turnover"] = np.log1p((close * volume).rolling(20).mean())

    df["High_20d"] = close / close.rolling(20).max() - 1
    df["High_60d"] = close / close.rolling(60).max() - 1
    df["Low_20d"] = close / close.rolling(20).min() - 1

    if {"Open", "High", "Low"}.issubset(df.columns):
        spread = df["High"] - df["Low"]
        df["Range"] = spread / close
        df["Close_pos"] = ((close - df["Low"]) / spread).where(spread > 0, 0.5)
        df["Overnight"] = df["Open"] / close.shift(1) - 1
        df["Intraday"] = close / df["Open"] - 1
        df["Range_10d"] = df["Range"].rolling(10).mean()
    else:
        for col in CANDLE_FEATURES:
            df[col] = np.nan

    return df.replace([np.inf, -np.inf], np.nan)


def build_panel(prices: pd.DataFrame, include_targets: bool = True) -> pd.DataFrame:
    """Features for every stock and date.

    `prices` needs code, Date, Close, Volume and ideally Open/High/Low.
    """
    prices = prices.dropna(subset=["Date", "Close"]).sort_values(["code", "Date"])
    frames = []
    for _, one in prices.groupby("code", sort=False):
        if len(one) < 61:
            continue
        one = add_indicators(one)
        if include_targets:
            one["Next_Date"] = one["Date"].shift(-1)
            one["Target_Return"] = one["Close"].shift(-1) / one["Close"] - 1
            if "Open" in one.columns:
                # What you could really earn: buy next open, sell next close.
                one["Tradable_Return"] = one["Close"].shift(-1) / one["Open"].shift(-1) - 1
        frames.append(one)
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    by_day = df.groupby("Date")
    daily = pd.DataFrame({
        "Mkt_1d": by_day["Return_1d"].median(),
        "Mkt_5d": by_day["Return_5d"].median(),
        "Mkt_20d": by_day["Return_20d"].median(),
        "Mkt_breadth": by_day["MA20_gap"].apply(lambda s: (s > 0).mean()),
    })
    df = df.join(daily, on="Date")
    for col in RANK_FEATURES:
        df[col] = by_day[col.removeprefix("Rank_")].rank(pct=True)

    if include_targets:
        bad = df["Target_Return"].abs() > MAX_VALID_MOVE
        df.loc[bad, "Target_Return"] = np.nan
        df["Excess_Return"] = df["Target_Return"] - df.groupby("Date")["Target_Return"].transform("median")
    return df
