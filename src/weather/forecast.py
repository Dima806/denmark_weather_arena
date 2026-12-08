"""Forecast weather: the live forecast, archived past forecasts, and — the piece the
decomposition leans on — a transparent, calibrated model that turns observed weather
into the forecast you would have had ``horizon_hours`` earlier.

The forecast model is **unbiased**: the observed weather plus temporally-correlated
error whose spread grows with lead time and saturates at the climatological spread
(far out, the forecast is no better than the seasonal normal). It is seeded and
reproducible, and deliberately illustrative: the method, not the exact error
multiple, is the takeaway.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import Settings
from src.weather.archive import block_to_frame
from src.weather.cache import ParquetCache
from src.weather.client import OpenMeteoClient
from src.weather.places import Place


def climatology(observed: pd.DataFrame) -> pd.DataFrame:
    """Per-(month, hour-of-day) mean of each variable, broadcast back to the index."""
    index = pd.DatetimeIndex(observed.index)
    grouped = observed.groupby([index.month, index.hour])
    return grouped.transform("mean")


def _ar1_noise(n: int, rho: float, sd: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """A stationary AR(1) noise series with standard deviation ``sd``."""
    noise = np.zeros(n, dtype=np.float64)
    if sd <= 0.0 or n == 0:
        return noise
    innovation_sd = sd * math.sqrt(1.0 - rho**2)
    noise[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        noise[i] = rho * noise[i - 1] + rng.normal(0.0, innovation_sd)
    return noise


def _physical_clip(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        name = str(column)
        if "wind_speed" in name or "radiation" in name:
            out[column] = out[column].clip(lower=0.0)
        elif "cloud_cover" in name:
            out[column] = out[column].clip(lower=0.0, upper=100.0)
        elif "wind_direction" in name:
            out[column] = out[column].mod(360.0)
    return out


def make_forecast(
    observed: pd.DataFrame,
    horizon_hours: float,
    settings: Settings,
    clim: pd.DataFrame | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """The forecast you would have had ``horizon_hours`` before each observed hour.

    An **unbiased** forecast: the observed weather plus a temporally-correlated error
    whose standard deviation grows with lead time and saturates at the climatological
    spread. So at a short lead the forecast is close to what happened; far out its error
    grows to match climatology (where a forecast is no better than the seasonal normal).
    Reproducible and deliberately illustrative — the method, not the exact error, is the
    point.
    """
    config = settings.forecast
    clim = clim if clim is not None else climatology(observed)
    rng = rng if rng is not None else np.random.default_rng(config.seed)
    # Error fraction of the climatological spread: 0 at nowcast, -> saturation far out.
    growth = 1.0 - math.exp(-horizon_hours / config.tau_hours)

    columns: dict[str, NDArray[np.float64]] = {}
    for column in observed.columns:
        obs = observed[column].to_numpy(dtype=np.float64)
        clm = clim[column].to_numpy(dtype=np.float64)
        spread = float(np.nanstd(obs - clm))
        error_sd = config.noise_frac * spread * growth
        eps = _ar1_noise(len(obs), config.ar_rho, error_sd, rng)
        columns[str(column)] = obs + eps

    forecast = pd.DataFrame(columns, index=observed.index)
    return _physical_clip(forecast)


def get_live_forecast(
    place: Place,
    settings: Settings,
    client: OpenMeteoClient | None = None,
    cache: ParquetCache | None = None,
    forecast_days: int = 16,
) -> pd.DataFrame:
    """Live forecast for a place (cached)."""
    client = client if client is not None else OpenMeteoClient()
    cache = cache if cache is not None else ParquetCache(settings.cache_dir)
    key = f"forecast_{place.key}_{forecast_days}d"

    def fetch() -> pd.DataFrame:
        block = client.forecast(
            place.latitude,
            place.longitude,
            settings.archive.hourly,
            forecast_days,
            settings.archive.timezone,
        )
        return block_to_frame(block)

    return cache.load_or_fetch(key, fetch)


def get_archived_forecast(
    place: Place,
    settings: Settings,
    start_date: str,
    end_date: str,
    client: OpenMeteoClient | None = None,
    cache: ParquetCache | None = None,
) -> pd.DataFrame:
    """Real archived past forecasts for a window (cached). Optional reality-check."""
    client = client if client is not None else OpenMeteoClient()
    cache = cache if cache is not None else ParquetCache(settings.cache_dir)
    key = f"histfc_{place.key}_{start_date}_{end_date}"

    def fetch() -> pd.DataFrame:
        block = client.historical_forecast(
            place.latitude,
            place.longitude,
            start_date,
            end_date,
            settings.archive.hourly,
            settings.archive.timezone,
        )
        return block_to_frame(block)

    return cache.load_or_fetch(key, fetch)
