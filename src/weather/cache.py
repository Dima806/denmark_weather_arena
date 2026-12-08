"""Parquet cache for weather responses.

Reproducible notebooks and offline CI depend on this: every fetched frame is written
to ``<cache_dir>/<key>.parquet`` and a repeat request is served from disk, never the
network. This is the one place in the data layer that uses a third-party library
(``pandas``/``pyarrow``); the client itself stays standard-library-only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd


class ParquetCache:
    """A tiny read-through cache keyed by string, backed by parquet files."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.parquet"

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def read(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(key))

    def write(self, key: str, frame: pd.DataFrame) -> None:
        frame.to_parquet(self.path(key))

    def load_or_fetch(self, key: str, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        """Return the cached frame if present, otherwise fetch, cache, and return it."""
        if self.exists(key):
            return self.read(key)
        frame = fetch()
        self.write(key, frame)
        return frame
