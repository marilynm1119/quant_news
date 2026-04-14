from __future__ import annotations

import sys
from pathlib import Path


def ensure_quant_ai_on_path() -> Path:
    """
    Make sibling `../quant_ai` importable as `import quant_ai`.

    Returns the resolved path that was added.
    """
    quant_news_root = Path(__file__).resolve().parents[1]
    quant_ai_root = (quant_news_root.parent / "quant_ai").resolve()
    if (quant_ai_root / "quant_ai").is_dir() and str(quant_ai_root) not in sys.path:
        sys.path.insert(0, str(quant_ai_root))
    return quant_ai_root

