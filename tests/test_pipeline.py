import numpy as np
import pandas as pd
import pytest

import history
import supabase_store as store
from common import code_from_symbol, normalize_code
from features import FEATURE_COLUMNS, build_panel
from modeling import apply_calibration
from signals import outlook


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2026-01-01", periods=120)
    frames = []
    for i in range(6):
        close = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
        frames.append(pd.DataFrame({
            "code": f"{1000 + i}", "Date": dates, "Open": close * 0.995, "High": close * 1.01,
            "Low": close * 0.98, "Close": close, "Volume": rng.integers(1e5, 1e6, len(dates)),
        }))
    return pd.concat(frames, ignore_index=True)


def test_codes_for_both_markets():
    assert code_from_symbol(pd.Series(["2330.TW", "4804.TWO"])).tolist() == ["2330", "4804"]
    assert normalize_code("2330.0") == "2330"


def test_features_never_use_the_future(prices):
    cut = prices["Date"].unique()[100]
    full = build_panel(prices, include_targets=False)
    early = build_panel(prices[prices["Date"] <= cut], include_targets=False)
    full = full[full["Date"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(full[FEATURE_COLUMNS], early.reset_index(drop=True)[FEATURE_COLUMNS])


def test_target_is_next_day_return(prices):
    one = build_panel(prices)
    one = one[one["code"] == "1000"].reset_index(drop=True)
    assert one["Target_Return"][70] == pytest.approx(one["Close"][71] / one["Close"][70] - 1)


def test_direction_and_price_never_disagree():
    cal = {"rank": [0.0, 1.0], "prob_up": [0.4, 0.6], "median_return": [0.001, 0.004]}
    df = apply_calibration(pd.DataFrame({"rank_pct": [0.1, 0.9]}), cal)
    assert df["pred_dir"].tolist() == ["DOWN", "UP"]
    assert df["pred_return"].iloc[0] <= 0 < df["pred_return"].iloc[1]


def test_outlook_boundaries():
    assert [outlook(x) for x in (0.95, 0.8, 0.5, 0.1, None)] == ["STRONG", "POSITIVE", "NEUTRAL", "WEAK", "NEUTRAL"]


def make_history(symbol, day, close, direction):
    return {"symbol": symbol, "prediction_date": pd.Timestamp(day), "target_date": pd.Timestamp(day) + pd.Timedelta(days=1),
            "today_close": close, "predicted_close": close, "predicted_return": 0.0, "predicted_direction": direction}


def test_evaluate_handles_holiday_flat_and_open(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    px = pd.DataFrame({
        "code": ["1", "1", "2", "2", "3"],
        "Date": pd.to_datetime(["2026-04-02", "2026-04-07", "2026-04-02", "2026-04-07", "2026-04-07"]),
        "Close": [50.0, 55.0, 10.0, 10.0, 5.0],
    })
    history.add_predictions(pd.DataFrame([
        make_history("1.TWO", "2026-04-02", 100.0, "UP"),
        make_history("2.TW", "2026-04-02", 10.0, "UP"),
        make_history("3.TW", "2026-04-07", 5.0, "UP"),
    ]))
    df = history.evaluate(history.load(), px).set_index("symbol")
    assert df.at["1.TWO", "actual_date"] == pd.Timestamp("2026-04-07")
    assert df.at["1.TWO", "actual_close"] == pytest.approx(110)
    assert bool(df.at["1.TWO", "direction_correct"]) is True
    assert df.at["2.TW", "actual_direction"] == "FLAT" and pd.isna(df.at["2.TW", "direction_correct"])
    assert pd.isna(df.at["3.TW", "actual_close"])
    history.save(df.reset_index())
    assert len(history.load()) == 3


def test_old_months_are_only_removed_once_supabase_has_them(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    history.save(pd.DataFrame([make_history("1.TW", f"2026-0{m}-05", 10.0, "UP") for m in range(1, 6)]).reindex(columns=history.COLUMNS))
    monkeypatch.setattr(store, "can_write", lambda: True)
    sent = []
    monkeypatch.setattr(store, "upsert", sent.append)
    monkeypatch.setattr(store, "count", lambda start, end: 1 if start == "2026-02-01" else 0)
    history.sync()
    assert sorted(f.stem for f in tmp_path.glob("*.csv")) == ["2026-01", "2026-03", "2026-04", "2026-05"]
    assert len(sent) == 5  # recent rows, and the four months Supabase was missing
