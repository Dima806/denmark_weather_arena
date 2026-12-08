"""Linear model with spline features — flexible enough to trace the power curve."""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def make_linear(alpha: float = 1.0, n_knots: int = 8, degree: int = 3) -> Any:
    """A spline-expanded ridge regression (sklearn Pipeline)."""
    return Pipeline(
        [
            ("spline", SplineTransformer(n_knots=n_knots, degree=degree)),
            ("scale", StandardScaler(with_mean=False)),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
