"""XGBoost — the house default model."""

from __future__ import annotations

from typing import Any

from xgboost import XGBRegressor


def make_xgb(
    n_estimators: int = 700,
    max_depth: int = 6,
    learning_rate: float = 0.03,
    n_jobs: int = 2,
    random_state: int = 0,
) -> Any:
    """A gradient-boosted tree ensemble sized for 2 CPU cores."""
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        n_jobs=n_jobs,
        random_state=random_state,
    )
