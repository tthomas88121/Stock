"""Compare past predictions with what the price did next."""
import pandas as pd

import history
from config import PRICES_PATH


def main():
    df = history.load()
    if df.empty:
        print("No prediction history yet.")
        return
    history.save(history.evaluate(df, pd.read_parquet(PRICES_PATH)))


if __name__ == "__main__":
    main()
