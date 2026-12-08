"""Turn real weather into a known-truth target: generation (and demand).

The planted truth is the power curve applied to real hub-height wind; we add seeded
Gaussian noise and the occasional outage so the series looks real without hiding the
truth. Everything is reproducible from the configured seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.config import Settings
from src.synthetic.demand import daylight_hours, demand_mw
from src.synthetic.power_curve import PowerCurve


def generate_generation(
    wind_speed: ArrayLike,
    curve: PowerCurve,
    settings: Settings,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Real wind -> synthetic per-unit generation with noise and outages."""
    config = settings.generate
    rng = rng if rng is not None else np.random.default_rng(config.seed)
    wind = np.asarray(wind_speed, dtype=np.float64)
    truth = curve.output(wind)
    noisy = truth + rng.normal(0.0, config.noise_sd, size=truth.shape)
    outage = rng.random(truth.shape) < config.outage_rate
    noisy = np.where(outage, 0.0, noisy)
    return np.clip(noisy, 0.0, curve.rated_capacity)


def generation_series(
    observed: pd.DataFrame,
    curve: PowerCurve,
    settings: Settings,
    wind_col: str = "wind_speed_100m",
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """Generation as a Series aligned to the observed-weather index."""
    values = generate_generation(
        observed[wind_col].to_numpy(dtype=np.float64), curve, settings, rng
    )
    return pd.Series(values, index=observed.index, name="generation")


def demand_series(
    observed: pd.DataFrame,
    settings: Settings,
    latitude: float,
    temp_col: str = "temperature_2m",
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """Secondary planted example: weather -> electricity demand (MW)."""
    index = pd.DatetimeIndex(observed.index)
    daylight = daylight_hours(index.day_of_year.to_numpy(dtype=np.float64), latitude)
    base = demand_mw(observed[temp_col].to_numpy(dtype=np.float64), daylight, settings)
    rng = rng if rng is not None else np.random.default_rng(settings.generate.seed + 1)
    noisy = base + rng.normal(0.0, settings.demand.noise_sd_mw, size=base.shape)
    return pd.Series(noisy, index=observed.index, name="demand_mw")
