from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

import pandas as pd


@dataclass(frozen=True)
class MassiveNewsRow:
    published_utc: pd.Timestamp
    ticker: str
    publisher_name: Optional[str]
    title: str
    description: str
    article_url: Optional[str]


def _as_utc_ts(value: Any) -> Optional[pd.Timestamp]:
    if not value:
        return None
    try:
        ts = pd.to_datetime(value, utc=True)
        if pd.isna(ts):
            return None
        return ts
    except Exception:
        return None


def parse_massive_results_json(path: str | Path) -> pd.DataFrame:
    """
    Parse Massive `v2/reference/news` response in the `results.json` style:
    {
      "results": [{ "published_utc": "...", "tickers": ["MSFT"], "publisher": {"name": ...}, ... }]
    }

    Returns a normalized DataFrame with one row per (article, ticker).
    """
    path = Path(path)
    payload = json.loads(path.read_text())
    if "results" not in payload:
        raise ValueError(f"{path} missing top-level 'results'")

    rows: list[dict[str, Any]] = []
    for item in payload.get("results", []):
        published_utc = _as_utc_ts(item.get("published_utc"))
        if published_utc is None:
            continue
        tickers: Iterable[str] = item.get("tickers") or []
        for ticker in tickers:
            if not ticker:
                continue
            publisher = item.get("publisher") or {}
            rows.append(
                {
                    "published_utc": published_utc,
                    "ticker": str(ticker).upper().strip(),
                    "publisher_name": publisher.get("name"),
                    "title": item.get("title") or "",
                    "description": item.get("description") or "",
                    "article_url": item.get("article_url"),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["ticker", "published_utc"]).reset_index(drop=True)
    return df


def parse_prixe_news_response(payload: dict[str, Any]) -> pd.DataFrame:
    """
    Parse Prixe response. Prixe sample has no timestamp, so this is mostly for
    display / storage until a timestamp field is available.
    """
    news_data = payload.get("news_data") or {}
    ticker = news_data.get("ticker")
    items = news_data.get("data") or []
    rows: list[dict[str, Any]] = []
    for item in items:
        rows.append(
            {
                "ticker": ticker,
                "title": item.get("title") or "",
                "body": item.get("body") or "",
                "url": item.get("url"),
            }
        )
    return pd.DataFrame(rows)


def parse_prixe_news_json(path: str | Path) -> pd.DataFrame:
    """
    Parse a saved Prixe response (like `results2.json` in this folder):
    {
      "news_data": { "ticker": "TSLA", "data": [{"published_date": "...", "title": "...", "body": "...", "url": "..."}]}
    }

    Returns a normalized DataFrame compatible with `build_labeled_dataset`.
    """
    path = Path(path)
    payload = json.loads(path.read_text())
    news_data = payload.get("news_data") or {}
    ticker = (news_data.get("ticker") or "").upper().strip()
    items = news_data.get("data") or []

    rows: list[dict[str, Any]] = []
    for item in items:
        published = _as_utc_ts(item.get("published_date"))
        if published is None:
            continue
        url = item.get("url")
        domain = urlparse(url).netloc if url else None
        rows.append(
            {
                "published_utc": published,
                "ticker": ticker,
                "publisher_name": domain or "prixe",
                "title": item.get("title") or "",
                "description": item.get("body") or item.get("summary") or "",
                "article_url": url,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["ticker", "published_utc"]).reset_index(drop=True)


def load_news_json(path: str | Path) -> pd.DataFrame:
    """
    Auto-detect Massive vs Prixe JSON schema and return a normalized DataFrame.
    """
    path = Path(path)
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and "results" in payload:
        return parse_massive_results_json(path)
    if isinstance(payload, dict) and "news_data" in payload:
        return parse_prixe_news_json(path)
    raise ValueError(f"Unrecognized news JSON schema in {path}")
