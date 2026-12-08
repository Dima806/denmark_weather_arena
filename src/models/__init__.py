"""Models, baselines, and the shared feature builder.

``wind_speed_10m`` is deliberately **excluded** from the model features: the planted
target depends only on hub-height wind (``wind_speed_100m``), so leaving 10 m wind out
keeps the curve-recovery demonstration clean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WIND_COL = "wind_speed_100m"

DEFAULT_WEATHER_FEATURES: tuple[str, ...] = (
    "wind_speed_100m",
    "wind_direction_100m",
    "temperature_2m",
    "cloud_cover",
    "shortwave_radiation",
    "surface_pressure",
)


def build_features(
    weather: pd.DataFrame,
    weather_features: tuple[str, ...] | None = None,
    add_time: bool = True,
) -> pd.DataFrame:
    """Turn a raw weather frame into a numeric model-feature frame."""
    selected = weather_features or tuple(
        c for c in DEFAULT_WEATHER_FEATURES if c in weather.columns
    )
    frame = pd.DataFrame(index=weather.index)
    for column in selected:
        if column == "wind_direction_100m":
            radians = np.deg2rad(weather[column].to_numpy(dtype=np.float64))
            frame["wind_dir_sin"] = np.sin(radians)
            frame["wind_dir_cos"] = np.cos(radians)
        else:
            frame[column] = weather[column].to_numpy(dtype=np.float64)
    if add_time:
        index = pd.DatetimeIndex(weather.index)
        hour = index.hour.to_numpy(dtype=np.float64)
        day_of_year = index.day_of_year.to_numpy(dtype=np.float64)
        frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        frame["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.0)
        frame["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.0)
    return frame
