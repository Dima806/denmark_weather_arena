"""The showpiece: split a model's error into its own share and the forecast's share.

Evaluate one trained model twice on the same target hours — once with observed
weather, once with forecast weather. Per hour the residuals satisfy an exact identity::

    (y - f(x_forecast)) = (y - f(x_observed)) + (f(x_observed) - f(x_forecast))
          r_forecast     =       r_observed      +         forecast_shift

So the extra error from using a forecast is exactly ``f(x_observed) - f(x_forecast)`` —
attributable to the forecast, not the estimator. When the model is good, ``r_observed``
is little more than the planted noise and the forecast term dwarfs it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass
class Decomposition:
    """Per-hour arrays plus the headline RMSEs of the error decomposition."""

    y_true: NDArray[np.float64]
    pred_observed: NDArray[np.float64]
    pred_forecast: NDArray[np.float64]
    resid_observed: NDArray[np.float64]
    forecast_shift: NDArray[np.float64]
    resid_forecast: NDArray[np.float64]
    rmse_observed: float
    rmse_forecast: float
    rmse_forecast_component: float
    error_ratio: float
    identity_max_abs_error: float


def decompose_forecast_error(
    model: Any,
    feature_fn: FeatureFn,
    weather_observed: pd.DataFrame,
    weather_forecast: pd.DataFrame,
    y_true: ArrayLike,
) -> Decomposition:
    """Compute the observed-vs-forecast error decomposition for one trained model."""
    pred_observed = np.asarray(model.predict(feature_fn(weather_observed)), dtype=np.float64)
    pred_forecast = np.asarray(model.predict(feature_fn(weather_forecast)), dtype=np.float64)
    true = np.asarray(y_true, dtype=np.float64)

    resid_observed = true - pred_observed
    forecast_shift = pred_observed - pred_forecast
    resid_forecast = true - pred_forecast

    rmse_observed = float(np.sqrt(np.mean(resid_observed**2)))
    rmse_forecast = float(np.sqrt(np.mean(resid_forecast**2)))
    rmse_component = float(np.sqrt(np.mean(forecast_shift**2)))
    identity_error = float(np.max(np.abs(resid_forecast - (resid_observed + forecast_shift))))

    return Decomposition(
        y_true=true,
        pred_observed=pred_observed,
        pred_forecast=pred_forecast,
        resid_observed=resid_observed,
        forecast_shift=forecast_shift,
        resid_forecast=resid_forecast,
        rmse_observed=rmse_observed,
        rmse_forecast=rmse_forecast,
        rmse_forecast_component=rmse_component,
        error_ratio=rmse_forecast / rmse_observed if rmse_observed > 0 else float("nan"),
        identity_max_abs_error=identity_error,
    )
