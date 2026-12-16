"""Minimal Supabase access over its REST API.

Environment variables:
  SUPABASE_URL              both the daily job and the dashboard
  SUPABASE_SECRET_KEY       daily job only; can write. Never give it to the dashboard.
  SUPABASE_PUBLISHABLE_KEY  dashboard; can only read
"""
import json
import os

import pandas as pd
import requests

PAGE = 1000
TIMEOUT = 30


def _url(table: str) -> str:
    return f"{os.environ['SUPABASE_URL'].strip().rstrip('/')}/rest/v1/{table}"


def _headers(key: str) -> dict:
    key = key.strip()
    headers = {"apikey": key}
    if not key.startswith("sb_"):  # older JWT style keys
        headers["Authorization"] = f"Bearer {key}"
    return headers


def can_write() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SECRET_KEY"))


def can_read() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_PUBLISHABLE_KEY"))


def _check(response: requests.Response) -> requests.Response:
    if not response.ok:
        raise RuntimeError(f"Supabase returned {response.status_code}: {response.text[:300]}")
    return response


def upsert(df: pd.DataFrame) -> None:
    headers = _headers(os.environ["SUPABASE_SECRET_KEY"]) | {
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal",
    }
    for i in range(0, len(df), PAGE):
        rows = json.loads(df.iloc[i:i + PAGE].to_json(orient="records", date_format="iso", double_precision=10))
        _check(requests.post(_url("predictions"), params={"on_conflict": "symbol,prediction_date"},
                             headers=headers, json=rows, timeout=TIMEOUT))
    print(f"Sent {len(df)} rows to Supabase")


def count(start: str, end: str) -> int:
    headers = _headers(os.environ["SUPABASE_SECRET_KEY"]) | {"Prefer": "count=exact"}
    response = _check(requests.head(
        _url("predictions"), headers=headers, timeout=TIMEOUT,
        params=[("select", "symbol"), ("prediction_date", f"gte.{start}"), ("prediction_date", f"lt.{end}")]))
    return int(response.headers["content-range"].split("/")[-1])


def read(table: str, params: dict) -> pd.DataFrame:
    rows, headers = [], _headers(os.environ["SUPABASE_PUBLISHABLE_KEY"])
    while True:
        page = _check(requests.get(_url(table), headers=headers, timeout=TIMEOUT,
                                   params=params | {"limit": PAGE, "offset": len(rows)})).json()
        rows += page
        if len(page) < PAGE:
            return pd.DataFrame(rows)
