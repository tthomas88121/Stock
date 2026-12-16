"""Small helpers shared by the daily job and the dashboard."""
import pandas as pd

from config import STOCK_LIST_PATH


def normalize_code(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().removesuffix(".0")


def code_from_symbol(symbols: pd.Series) -> pd.Series:
    """'2330.TW' and '4804.TWO' become '2330' and '4804'."""
    return symbols.astype(str).str.strip().str.replace(r"\.(TWO|TW)$", "", regex=True)


def load_stock_list() -> pd.DataFrame:
    df = pd.read_csv(STOCK_LIST_PATH, dtype=str, encoding="utf-8-sig")
    df["code"] = df["code"].map(normalize_code)
    return df
