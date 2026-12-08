"""Measure how well a trained model recovers the PLANTED power curve.

Sweep hub-height wind across a grid, holding the other features at their median and
the time features at a fixed reference hour, and predict. The predicted response
should trace the planted curve on observed weather — the "gorgeous backtest".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from src.models import WIND_COL, build_features
from src.synthetic.power_curve import PowerCurve

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


def recover_curve(
    model: Any,
    reference_weather: pd.DataFrame,
    curve: PowerCurve,
    wind_grid: np.ndarray | None = None,
    wind_col: str = WIND_COL,
    feature_fn: FeatureFn = build_features,
) -> pd.DataFrame:
    """Predicted vs planted generation across a wind-speed grid.

    The grid spans the operating range (0 to cut-out). Wind above cut-out is so rarely
    observed that no model can learn the shut-off from data — a separate point, not a
    recovery failure — so it is left out of the recovery metric.
    """
    if wind_grid is None:
        wind_grid = np.linspace(0.0, curve.cut_out_speed, 160)
    count = len(wind_grid)

    reference_time = pd.Timestamp("2022-06-15 12:00", tz="UTC")
    index = pd.DatetimeIndex([reference_time] * count)
    medians = reference_weather.median(numeric_only=True)
    data = {column: np.full(count, float(medians[column])) for column in reference_weather.columns}
    frame = pd.DataFrame(data, index=index)
    frame[wind_col] = np.asarray(wind_grid, dtype=np.float64)

    predicted = np.asarray(model.predict(feature_fn(frame)), dtype=np.float64)
    planted = curve.output(wind_grid)
    return pd.DataFrame({"wind_speed": wind_grid, "predicted": predicted, "planted": planted})


def recovery_rmse(recovered: pd.DataFrame) -> float:
    """RMSE between the recovered and planted curves across the grid."""
    error = recovered["predicted"].to_numpy(dtype=np.float64) - recovered["planted"].to_numpy(
        dtype=np.float64
    )
    return float(np.sqrt(np.mean(error**2)))
