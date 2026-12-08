"""A secondary PLANTED target: weather -> electricity demand.

Demand rises with heating degree-days (cold) and cooling degree-days (heat) and
falls with daylight. A second, correlated use case alongside wind generation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.config import Settings


def daylight_hours(day_of_year: ArrayLike, latitude_deg: float) -> NDArray[np.float64]:
    """Hours of daylight from latitude and day-of-year (a standard CBM approximation)."""
    lat = math_radians(latitude_deg)
    doy = np.asarray(day_of_year, dtype=np.float64)
    declination = 0.4093 * np.sin(2.0 * np.pi / 365.0 * (doy - 81.0))
    cos_hour_angle = np.clip(-np.tan(lat) * np.tan(declination), -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(cos_hour_angle)


def demand_mw(
    temperature_c: ArrayLike,
    daylight_h: ArrayLike,
    settings: Settings,
) -> NDArray[np.float64]:
    """Planted demand (MW) from temperature degree-days and daylight."""
    config = settings.demand
    temp = np.asarray(temperature_c, dtype=np.float64)
    daylight = np.asarray(daylight_h, dtype=np.float64)
    hdd = np.clip(config.hdd_base_c - temp, 0.0, None)
    cdd = np.clip(temp - config.cdd_base_c, 0.0, None)
    return (
        config.base_mw
        + config.hdd_coef_mw_per_degc * hdd
        + config.cdd_coef_mw_per_degc * cdd
        + config.daylight_coef_mw_per_hour * daylight
    )


def math_radians(degrees: float) -> float:
    return degrees * np.pi / 180.0
