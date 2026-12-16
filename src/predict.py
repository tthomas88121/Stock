"""Rank every stock for the next trading day."""
import joblib
import numpy as np
import pandas as pd

import history
from common import load_stock_list
from config import DAILY_ALL_PATH, MODEL_PATH, PRICES_PATH, TOP_PATH
from features import build_panel
from modeling import MIN_TURNOVER, TOP_N, add_rank, apply_calibration, usable
from signals import outlook

MIN_DAY_COVERAGE = 0.5


def latest_full_day(panel: pd.DataFrame) -> pd.Timestamp:
    """The newest date most stocks have, so ranks are never computed on a half-loaded day."""
    sizes = panel.groupby("Date").size().sort_index()
    return sizes[sizes >= sizes.tail(20).median() * MIN_DAY_COVERAGE].index.max()


def predict(panel: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    today = usable(panel[panel["Date"] == latest_full_day(panel)])
    df = apply_calibration(add_rank(today, bundle["model"]), bundle["calibration"])
    df["pred_price"] = df["Close"] * (1 + df["pred_return"])
    df["signal"] = df["rank_pct"].map(outlook)
    df["tradable"] = df["Log_turnover"] > np.log(MIN_TURNOVER)
    return df.sort_values("score", ascending=False)


def main():
    panel = build_panel(pd.read_parquet(PRICES_PATH), include_targets=False)
    df = predict(panel, joblib.load(MODEL_PATH)).merge(load_stock_list(), on="code")
    if df.empty:
        raise RuntimeError("No predictions were produced.")

    out = df[["Date", "code", "name", "market", "industry", "ticker", "Close", "Return_1d", "Volume",
              "MA20", "MA60", "RSI14", "rank_pct", "prob_up", "pred_return", "pred_price",
              "pred_dir", "signal", "tradable"]]
    kwargs = dict(index=False, encoding="utf-8-sig", float_format="%.6g", date_format="%Y-%m-%d")
    out.to_csv(DAILY_ALL_PATH, **kwargs)
    out[out["tradable"]].head(TOP_N).to_csv(TOP_PATH, **kwargs)

    history.add_predictions(pd.DataFrame({
        "symbol": df["ticker"],
        "prediction_date": df["Date"],
        "target_date": df["Date"] + pd.offsets.BDay(1),
        "today_close": df["Close"],
        "predicted_close": df["pred_price"],
        "predicted_return": df["pred_return"],
        "predicted_direction": df["pred_dir"],
    }))
    print(f"Saved {len(out)} predictions for {df['Date'].iloc[0]:%Y-%m-%d}")


if __name__ == "__main__":
    main()
