"""The parquet cache round-trips and serves a repeat request without re-fetching."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.weather.cache import ParquetCache


def _frame() -> pd.DataFrame:
    index = pd.to_datetime(["2023-01-01T00:00", "2023-01-01T01:00"], utc=True)
    frame = pd.DataFrame({"wind_speed_100m": [11.0, 12.0]}, index=index)
    frame.index.name = "time"
    return frame


def test_roundtrip(tmp_path: Path) -> None:
    cache = ParquetCache(tmp_path)
    frame = _frame()
    cache.write("sample", frame)
    pd.testing.assert_frame_equal(cache.read("sample"), frame)


def test_load_or_fetch_calls_once(tmp_path: Path) -> None:
    cache = ParquetCache(tmp_path)
    calls = {"n": 0}

    def fetch() -> pd.DataFrame:
        calls["n"] += 1
        return _frame()

    first = cache.load_or_fetch("key", fetch)  # miss -> fetch
    second = cache.load_or_fetch("key", fetch)  # hit -> from parquet, no fetch

    assert calls["n"] == 1
    assert list(first["wind_speed_100m"]) == list(second["wind_speed_100m"]) == [11.0, 12.0]
