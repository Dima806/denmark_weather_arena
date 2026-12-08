"""Gradient-boosted trees (scikit-learn's histogram implementation)."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor


def make_gbt(
    max_iter: int = 300,
    learning_rate: float = 0.05,
    random_state: int = 0,
) -> Any:
    """A histogram gradient-boosting regressor."""
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        random_state=random_state,
    )
