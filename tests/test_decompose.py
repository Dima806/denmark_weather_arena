"""Observed beats forecast, and the error decomposition sums exactly (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Settings
from src.evaluation.decompose import decompose_forecast_error
from src.models import build_features
from src.models.trees import make_gbt
from src.synthetic.generate import generation_series
from src.synthetic.power_curve import PowerCurve
from src.weather.forecast import make_forecast


def test_decomposition_sums_and_forecast_is_worse(
    settings: Settings, synthetic_weather: pd.DataFrame
) -> None:
    params = settings.power_curve
    curve = PowerCurve(
        params.cut_in_speed, params.rated_speed, params.cut_out_speed, params.rated_capacity
    )
    target = generation_series(synthetic_weather, curve, settings).to_numpy()

    model = make_gbt(max_iter=150)
    model.fit(build_features(synthetic_weather), target)

    forecast = make_forecast(synthetic_weather, 24.0, settings, rng=np.random.default_rng(1))
    decomposition = decompose_forecast_error(
        model, build_features, synthetic_weather, forecast, target
    )

    # The per-hour identity r_forecast == r_observed + forecast_shift holds exactly.
    assert decomposition.identity_max_abs_error < 1e-9
    # Forecast-weather error exceeds observed-weather error.
    assert decomposition.rmse_forecast > decomposition.rmse_observed
    assert decomposition.error_ratio > 1.0
