"""The arena harness: train each model, score it against the baselines on observed weather."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from src.evaluation.metrics import mae, rmse, skill_score
from src.models import build_features
from src.models.baselines import climatology_forecast, persistence_forecast

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]
ModelFactory = Callable[[], Any]


def train_and_predict(
    model: Any,
    weather_train: pd.DataFrame,
    y_train: pd.Series,
    weather_test: pd.DataFrame,
    feature_fn: FeatureFn = build_features,
) -> pd.Series:
    """Fit on observed training weather and predict observed test weather."""
    features_train = feature_fn(weather_train)
    target = y_train.reindex(weather_train.index)
    keep = target.notna().to_numpy()
    model.fit(features_train[keep], target.to_numpy()[keep])
    predicted = model.predict(feature_fn(weather_test))
    return pd.Series(predicted, index=weather_test.index, name="prediction")


def _score(
    name: str,
    y_true: pd.Series,
    prediction: pd.Series,
    persistence: pd.Series,
    climo: pd.Series,
) -> dict[str, Any]:
    return {
        "model": name,
        "rmse": rmse(y_true, prediction),
        "mae": mae(y_true, prediction),
        "skill_vs_persistence": skill_score(y_true, prediction, persistence),
        "skill_vs_climatology": skill_score(y_true, prediction, climo),
    }


def run_arena(
    model_factories: dict[str, ModelFactory],
    weather_train: pd.DataFrame,
    weather_test: pd.DataFrame,
    y_all: pd.Series,
    feature_fn: FeatureFn = build_features,
    persistence_lag: int = 24,
) -> pd.DataFrame:
    """Score each model and both baselines on the observed-weather test set."""
    y_train = y_all.reindex(weather_train.index)
    y_test = y_all.reindex(weather_test.index)
    persistence = persistence_forecast(y_all, persistence_lag).reindex(weather_test.index)
    climo = climatology_forecast(y_train, weather_test.index)

    rows: list[dict[str, Any]] = [
        _score("persistence", y_test, persistence, persistence, climo),
        _score("climatology", y_test, climo, persistence, climo),
    ]
    for name, factory in model_factories.items():
        prediction = train_and_predict(factory(), weather_train, y_train, weather_test, feature_fn)
        rows.append(_score(name, y_test, prediction, persistence, climo))
    return pd.DataFrame(rows)


def feature_importances(
    model: Any,
    features_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Permutation importance of each feature (model-agnostic)."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model,
        features_test,
        y_test.to_numpy(),
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {"feature": list(features_test.columns), "importance": result.importances_mean}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
