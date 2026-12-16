"""The one rule that turns a model rank into an outlook label.

`rank_pct` is the stock's position among all stocks that day (1.0 = best).
The labels describe expected strength relative to the market. They are not
buy or sell advice; see the backtest for what following them would have earned.
"""
import pandas as pd

STRONG, POSITIVE, NEUTRAL, WEAK = "STRONG", "POSITIVE", "NEUTRAL", "WEAK"
ORDER = [STRONG, POSITIVE, NEUTRAL, WEAK]


def outlook(rank_pct) -> str:
    if rank_pct is None or pd.isna(rank_pct):
        return NEUTRAL
    if rank_pct >= 0.95:
        return STRONG
    if rank_pct >= 0.80:
        return POSITIVE
    if rank_pct >= 0.20:
        return NEUTRAL
    return WEAK
