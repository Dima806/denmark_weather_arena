"""Scoring: RMSE, MAE, skill score vs a baseline, and CRPS for probabilistic output."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _aligned(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    keep = ~(np.isnan(true) | np.isnan(pred))
    return true[keep], pred[keep]


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    true, pred = _aligned(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    true, pred = _aligned(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def skill_score(y_true: ArrayLike, y_pred: ArrayLike, y_reference: ArrayLike) -> float:
    """1 - error(model) / error(baseline). Positive means the model beats the baseline."""
    reference = rmse(y_true, y_reference)
    if reference == 0.0:
        return float("nan")
    return 1.0 - rmse(y_true, y_pred) / reference


def _normal_cdf(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _normal_pdf(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)


def crps_gaussian(y_true: ArrayLike, mu: ArrayLike, sigma: ArrayLike) -> float:
    """Mean CRPS of a Gaussian predictive distribution (closed form, lower is better)."""
    true = np.asarray(y_true, dtype=np.float64)
    mean = np.asarray(mu, dtype=np.float64)
    spread = np.clip(np.asarray(sigma, dtype=np.float64), 1e-9, None)
    z = (true - mean) / spread
    crps = spread * (
        z * (2.0 * _normal_cdf(z) - 1.0) + 2.0 * _normal_pdf(z) - 1.0 / math.sqrt(math.pi)
    )
    return float(np.mean(crps))
