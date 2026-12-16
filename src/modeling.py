"""The model, its calibration and the walk-forward test.

The model learns which stocks will beat the typical stock the next day. The
market's own direction is close to unpredictable from prices, so ranking stocks
against each other is the part that carries signal.
"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from features import FEATURE_COLUMNS

TRAIN_DAYS = 760
TEST_DAYS = 120
FOLDS = 6
MIN_TURNOVER = 2e7  # NT$ per day; below this the top list could not be traded
TOP_N = 10
# Day trade round trip: 0.1425% commission twice plus 0.15% tax.
ROUND_TRIP_COST = 0.00435
LOCKED_OPEN = 0.095  # opens at the limit-up price: nobody can buy


def new_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="logloss",
    )


def usable(panel: pd.DataFrame) -> pd.DataFrame:
    return panel[(panel["Volume"] > 0) & panel["MA60_gap"].notna()]


def fit(train: pd.DataFrame) -> XGBClassifier:
    train = train[train["Excess_Return"].notna() & (train["Excess_Return"] != 0)]
    return new_model().fit(train[FEATURE_COLUMNS], train["Excess_Return"] > 0)


def add_rank(df: pd.DataFrame, model) -> pd.DataFrame:
    df = df.copy()
    df["score"] = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    df["rank_pct"] = df.groupby("Date")["score"].rank(pct=True)
    return df


def fit_calibration(scored: pd.DataFrame, bins: int = 20) -> dict:
    """What actually happened, on unseen days, to stocks at each rank."""
    scored = scored.dropna(subset=["Target_Return"])
    bucket = np.minimum((scored["rank_pct"] * bins).astype(int), bins - 1)
    moved = scored["Target_Return"] != 0
    prob = (scored["Target_Return"] > 0)[moved].groupby(bucket[moved]).mean()
    median = scored["Target_Return"].groupby(bucket).median()
    smooth = lambda s: s.reindex(range(bins)).interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean()
    return {
        "rank": [(i + 0.5) / bins for i in range(bins)],
        "prob_up": smooth(prob).tolist(),
        "median_return": smooth(median).tolist(),
    }


def apply_calibration(df: pd.DataFrame, cal: dict) -> pd.DataFrame:
    df = df.copy()
    df["prob_up"] = np.interp(df["rank_pct"], cal["rank"], cal["prob_up"])
    ret = np.interp(df["rank_pct"], cal["rank"], cal["median_return"])
    up = df["prob_up"] >= 0.5
    # Keep the expected move on the same side as the direction call.
    df["pred_return"] = np.where(up, np.maximum(ret, 0), np.minimum(ret, 0))
    df["pred_dir"] = np.where(up, "UP", "DOWN")
    return df


def walk_forward(panel: pd.DataFrame) -> pd.DataFrame:
    """Score each test day with a model trained only on earlier days."""
    df = usable(panel)
    df = df[df["Target_Return"].notna()]
    dates = np.sort(df["Date"].unique())
    out = []
    for fold in np.array_split(dates[-TEST_DAYS:], FOLDS):
        start = np.searchsorted(dates, fold[0])
        # The last earlier day is dropped: its answer is the fold's first close.
        train = df[(df["Date"] < dates[start - 1])
                   & (df["Date"] >= fold[0] - np.timedelta64(TRAIN_DAYS, "D"))]
        out.append(add_rank(df[df["Date"].isin(fold)], fit(train)).assign(fold=len(out)))
        print(f"Walk-forward fold {len(out)}/{FOLDS} done", flush=True)
    return pd.concat(out, ignore_index=True)


def backtest(scored: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Daily result of buying the top ranked stocks at the next open and selling at that close."""
    df = scored[scored["Log_turnover"] > np.log(MIN_TURNOVER)].dropna(subset=["Tradable_Return"])
    gap = (1 + df["Target_Return"]) / (1 + df["Tradable_Return"]) - 1
    df = df[gap < LOCKED_OPEN]
    market = df.groupby("Date")["Tradable_Return"].mean()
    top = df[df.groupby("Date")["score"].rank(ascending=False, method="first") <= top_n]
    by_day = top.groupby("Date")
    res = pd.DataFrame({
        "paper": by_day["Target_Return"].mean(),
        "gross": by_day["Tradable_Return"].mean(),
        "market": market,
    })
    res["net"] = res["gross"] - ROUND_TRIP_COST
    for col in ("gross", "net", "market"):
        res[f"cum_{col}"] = (1 + res[col]).cumprod() - 1
    return res.reset_index()


def summarise(scored: pd.DataFrame, bt: pd.DataFrame) -> dict:
    # Calibrate on the earlier folds and measure direction on the later ones.
    split = FOLDS // 2
    late = apply_calibration(scored[scored["fold"] >= split], fit_calibration(scored[scored["fold"] < split]))
    late = late[late["Target_Return"] != 0]
    up = late["Target_Return"] > 0
    ic = scored.groupby("Date")[["score", "Target_Return"]].apply(
        lambda g: g["score"].corr(g["Target_Return"], method="spearman"))
    return {
        "direction_accuracy": float(((late["pred_dir"] == "UP") == up).mean()),
        "direction_baseline": float(max(up.mean(), 1 - up.mean())),
        "rank_ic": float(ic.mean()),
        "rank_ic_positive_days": float((ic > 0).mean()),
        "top_n": TOP_N,
        "top_paper_return": float(bt["paper"].mean()),
        "top_tradable_return": float(bt["gross"].mean()),
        "top_net_return": float(bt["net"].mean()),
        "market_tradable_return": float(bt["market"].mean()),
        "round_trip_cost": ROUND_TRIP_COST,
        "test_start": f"{scored['Date'].min():%Y-%m-%d}",
        "test_end": f"{scored['Date'].max():%Y-%m-%d}",
        "test_rows": int(len(scored)),
    }
