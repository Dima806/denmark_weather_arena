"""Observed hourly history (the ERA5 archive) for training and ground truth."""

from __future__ import annotations

import pandas as pd

from src.config import Settings
from src.weather.cache import ParquetCache
from src.weather.client import HourlyBlock, OpenMeteoClient
from src.weather.places import Place


def block_to_frame(block: HourlyBlock) -> pd.DataFrame:
    """Normalised hourly block -> float DataFrame indexed by UTC time."""
    frame = pd.DataFrame(block)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.set_index("time").sort_index()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.astype("float64")


def get_observed(
    place: Place,
    settings: Settings,
    client: OpenMeteoClient | None = None,
    cache: ParquetCache | None = None,
) -> pd.DataFrame:
    """Observed weather for a place over the configured archive window (cached)."""
    client = client if client is not None else OpenMeteoClient()
    cache = cache if cache is not None else ParquetCache(settings.cache_dir)
    archive = settings.archive
    key = f"archive_{place.key}_{archive.start_date}_{archive.end_date}"

    def fetch() -> pd.DataFrame:
        block = client.archive(
            place.latitude,
            place.longitude,
            archive.start_date,
            archive.end_date,
            archive.hourly,
            archive.timezone,
        )
        return block_to_frame(block)

    return cache.load_or_fetch(key, fetch)
