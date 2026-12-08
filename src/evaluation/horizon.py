"""Error vs forecast lead time: 1 hour ahead is easy, far out it approaches climatology."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.config import Settings
from src.evaluation.metrics import rmse
from src.weather.forecast import climatology, make_forecast

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


def horizon_curve(
    model: Any,
    feature_fn: FeatureFn,
    weather_observed: pd.DataFrame,
    y_true: ArrayLike,
    settings: Settings,
    clim: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """RMSE of the model's prediction as the forecast lead time grows."""
    clim = clim if clim is not None else climatology(weather_observed)
    true = np.asarray(y_true, dtype=np.float64)

    rows: list[dict[str, float]] = []
    for horizon in settings.horizons_hours:
        rng = np.random.default_rng(settings.forecast.seed + int(horizon))
        forecast_weather = make_forecast(weather_observed, horizon, settings, clim=clim, rng=rng)
        predicted = model.predict(feature_fn(forecast_weather))
        rows.append({"horizon_hours": float(horizon), "rmse": rmse(true, predicted)})
    return pd.DataFrame(rows)
