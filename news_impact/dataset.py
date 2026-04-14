from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabeledNewsDataset:
    X: pd.DataFrame
    y: pd.Series
    meta: dict


def _floor_to_bucket(ts: pd.Series, bar_minutes: int) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.floor(f"{bar_minutes}min")


def build_labeled_dataset(
    *,
    news: pd.DataFrame,
    market_features: pd.DataFrame,
    symbol_col: str = "symbol",
    bucket_col: str = "bucket",
    price_col: str = "c",
    vol_col: str = "atr_proxy",
    bar_minutes: int = 5,
    horizon_bars: int = 6,
    impact_threshold: float = 0.5,
    text_col: str = "text",
) -> LabeledNewsDataset:
    """
    Build one row per article:
      X = market state at publish bucket + publisher/text fields
      y = 1 if abs(return_scaled) >= impact_threshold else 0

    `news` expected columns:
      - published_utc (tz-aware)
      - ticker
      - title
      - description
      - publisher_name
    """
    required = {"published_utc", "ticker", "title", "description", "publisher_name"}
    missing = required - set(news.columns)
    if missing:
        raise ValueError(f"news missing columns: {sorted(missing)}")

    if market_features.empty:
        raise ValueError("market_features is empty")
    if bucket_col not in market_features.columns:
        raise ValueError(f"market_features missing {bucket_col!r}")

    market = market_features.copy()
    market[bucket_col] = pd.to_datetime(market[bucket_col], utc=True)
    market = market.sort_values(bucket_col).reset_index(drop=True)

    # Index market features by bucket for fast joins.
    market_by_bucket = market.set_index(bucket_col, drop=False)

    events = news.copy()
    events["bucket"] = _floor_to_bucket(events["published_utc"], bar_minutes)

    rows: list[dict] = []
    labels: list[int] = []
    skipped = 0

    buckets = market_by_bucket.index
    bucket_to_pos = {b: i for i, b in enumerate(buckets)}

    for _, event in events.iterrows():
        bucket = event["bucket"]
        if bucket not in market_by_bucket.index:
            skipped += 1
            continue
        pos = bucket_to_pos[bucket]
        forward_pos = pos + horizon_bars
        if forward_pos >= len(buckets):
            skipped += 1
            continue

        now = market_by_bucket.iloc[pos]
        future = market_by_bucket.iloc[forward_pos]
        price_now = float(now.get(price_col, np.nan))
        price_future = float(future.get(price_col, np.nan))
        vol_now = float(now.get(vol_col, np.nan))
        if not np.isfinite(price_now) or not np.isfinite(price_future) or price_now == 0:
            skipped += 1
            continue
        if not np.isfinite(vol_now) or vol_now == 0:
            skipped += 1
            continue

        ret = (price_future - price_now) / price_now
        ret_scaled = ret / vol_now
        impact = int(abs(ret_scaled) >= impact_threshold)

        text = f"{event.get('title','')}\n{event.get('description','')}".strip()
        row = {
            "published_utc": event["published_utc"],
            "ticker": event["ticker"],
            "publisher_name": event.get("publisher_name"),
            text_col: text,
            "ret": ret,
            "ret_scaled": ret_scaled,
        }

        # Add numeric market features at event time (excluding obvious IDs).
        for col, value in now.items():
            if col in {symbol_col, bucket_col}:
                continue
            row[col] = value

        rows.append(row)
        labels.append(impact)

    X = pd.DataFrame(rows)
    y = pd.Series(labels, name="impact")
    meta = {
        "rows": int(len(X)),
        "skipped": int(skipped),
        "horizon_bars": int(horizon_bars),
        "impact_threshold": float(impact_threshold),
        "bar_minutes": int(bar_minutes),
    }
    return LabeledNewsDataset(X=X, y=y, meta=meta)

