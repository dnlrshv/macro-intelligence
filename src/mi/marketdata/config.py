"""Where market-data caches live. Everything resolves under `MI_DATA_ROOT`."""

import os
from pathlib import Path

DEFAULT_DATA_ROOT = "/Volumes/mi-archive/market-intelligence"


def data_root() -> Path:
    root = Path(os.environ.get("MI_DATA_ROOT") or DEFAULT_DATA_ROOT)
    if not root.is_absolute():
        raise ValueError(f"MI_DATA_ROOT must be an absolute path, got {str(root)!r}")
    return root


def cache_root() -> Path:
    """`MI_DATA_ROOT/cache/marketdata` (not created here)."""
    return data_root() / "cache" / "marketdata"
