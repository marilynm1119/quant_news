# News impact model (quant_news)

This folder trains a simple **news-impact classifier** inside `quant_news`, while **reusing the market-feature pipeline from** `../quant_ai`.

Goal: learn whether a news article is likely to have *material impact* on a ticker, using:
- Market state at publish time (from `quant_ai.features.build_feature_matrix`)
- News text (TF-IDF of title+description)
- Publisher (one-hot)

## Setup

This code expects the same Python deps as `quant_ai` (`pandas`, `numpy`, `scikit-learn`, `joblib`, `pymongo`). If your default `python` doesn’t have them, run with your project env (e.g. `~/.pyenv/shims/python`).

Environment variables (same as `quant_ai`):
- `MONGO_URI` (default `mongodb://localhost:27017`)
- `MONGO_DB` (default `quant_orders`)
- Optional: `MONGO_UNDERLYING`, `MONGO_OPTIONS`, `MONGO_ORDERBOOK`, `MONGO_OPTION_SKEW`, `MONGO_SIGNALS_STATE`

## Training

Use a Massive `results.json` file (see `results.json` / `results2.json` in this folder for the schema).

Example:

```bash
python -m news_impact.train_news_impact \
  --news-json results2.json \
  --symbol MSFT \
  --artifact artifacts/msft_news_impact.joblib \
  --horizon-bars 6 \
  --impact-threshold 0.5
```

Notes:
- Labels are derived from *forward return scaled by ATR proxy* at the publish bucket.
- Samples without a matching market bucket (outside market hours / missing bars) are skipped.
