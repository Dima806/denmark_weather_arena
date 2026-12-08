"""A model recovers the planted curve on observed weather, within tolerance (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Settings
from src.models import build_features
from src.models.recover import recover_curve
from src.models.trees import make_gbt
from src.synthetic.generate import generation_series
from src.synthetic.power_curve import PowerCurve


def _curve(settings: Settings) -> PowerCurve:
    params = settings.power_curve
    return PowerCurve(
        params.cut_in_speed, params.rated_speed, params.cut_out_speed, params.rated_capacity
    )


def test_model_recovers_planted_curve(settings: Settings, synthetic_weather: pd.DataFrame) -> None:
    curve = _curve(settings)
    target = generation_series(synthetic_weather, curve, settings)

    model = make_gbt(max_iter=150)
    model.fit(build_features(synthetic_weather), target.to_numpy())

    recovered = recover_curve(model, synthetic_weather, curve)
    # Measure over the well-sampled range (below cut-out), where the data supports recovery.
    in_range = recovered[recovered["wind_speed"] <= 22.0]
    error = in_range["predicted"].to_numpy() - in_range["planted"].to_numpy()
    assert float(np.sqrt(np.mean(error**2))) < 0.08
