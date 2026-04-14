from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .dataset import build_labeled_dataset
from .news_parsers import load_news_json
from .quant_ai_bridge import ensure_quant_ai_on_path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train news impact model per ticker.")
    p.add_argument("--news-json", required=True, help="Path to Massive results.json")
    p.add_argument("--symbol", required=True, help="Ticker/symbol (e.g. MSFT)")
    p.add_argument("--artifact", required=True, help="Output joblib path")
    p.add_argument("--horizon-bars", type=int, default=6, help="Forward bars for label")
    p.add_argument(
        "--impact-threshold",
        type=float,
        default=0.5,
        help="Threshold on abs(ret_scaled) for impact=1",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional cap on number of news rows (0=all)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    ensure_quant_ai_on_path()

    from quant_ai.config import default_field_config, default_pipeline_config, load_mongo_config
    from quant_ai.features import build_feature_matrix
    from quant_ai.pipeline import default_feature_cols

    symbol = args.symbol.upper().strip()
    news = load_news_json(args.news_json)
    news = news.loc[news["ticker"] == symbol].copy()
    if args.max_rows and args.max_rows > 0:
        news = news.tail(args.max_rows).reset_index(drop=True)
    if news.empty:
        raise SystemExit(f"No Massive news rows for symbol={symbol} in {args.news_json}")

    mongo = load_mongo_config()
    fields = default_field_config()
    pipe_cfg = default_pipeline_config()

    start = pd.to_datetime(news["published_utc"].min(), utc=True) - pd.Timedelta("2D")
    end = pd.to_datetime(news["published_utc"].max(), utc=True) + pd.Timedelta(
        minutes=pipe_cfg.bar_minutes * (args.horizon_bars + 5)
    )

    market_features, _ = build_feature_matrix(
        mongo, fields, pipe_cfg, start=start, end=end, symbol=symbol
    )
    if market_features.empty:
        raise SystemExit("No market features returned from Mongo; check MONGO_* env vars.")

    dataset = build_labeled_dataset(
        news=news,
        market_features=market_features,
        symbol_col=fields.symbol,
        bucket_col="bucket",
        price_col=fields.close,
        vol_col=fields.atr_proxy,
        bar_minutes=pipe_cfg.bar_minutes,
        horizon_bars=args.horizon_bars,
        impact_threshold=args.impact_threshold,
        text_col="text",
    )
    X = dataset.X
    y = dataset.y
    if X.empty:
        raise SystemExit(f"No labeled rows (skipped={dataset.meta['skipped']}).")

    numeric_cols = default_feature_cols(fields)
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    if not numeric_cols:
        raise SystemExit("No numeric feature columns found in joined dataset.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("publisher", OneHotEncoder(handle_unknown="ignore"), ["publisher_name"]),
            (
                "text",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    stop_words="english",
                ),
                "text",
            ),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf = Pipeline([("prep", preprocessor), ("model", model)])
    clf.fit(X, y)

    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": clf,
            "symbol": symbol,
            "meta": dataset.meta,
            "numeric_cols": numeric_cols,
            "news_source": str(args.news_json),
        },
        artifact_path,
    )
    print(f"saved={artifact_path} rows={len(X)} pos_rate={float(y.mean()):.3f}")


if __name__ == "__main__":
    main()
