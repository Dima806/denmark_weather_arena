"""Shared, fully-offline test fixtures (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Settings, get_settings


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def synthetic_weather() -> pd.DataFrame:
    """Deterministic hourly weather (no network) with realistic wind, for model tests."""
    rng = np.random.default_rng(0)
    count = 4000
    index = pd.date_range("2022-01-01", periods=count, freq="h", tz="UTC")
    steps = np.arange(count)
    wind = np.clip(rng.weibull(2.0, count) * 7.5, 0.0, 35.0)
    return pd.DataFrame(
        {
            "wind_speed_100m": wind,
            "wind_direction_100m": rng.uniform(0.0, 360.0, count),
            "temperature_2m": 8.0 + 6.0 * np.sin(steps / 180.0) + rng.normal(0.0, 1.0, count),
            "cloud_cover": rng.uniform(0.0, 100.0, count),
            "shortwave_radiation": np.clip(rng.normal(90.0, 80.0, count), 0.0, None),
            "surface_pressure": rng.normal(1013.0, 8.0, count),
        },
        index=index,
    )
