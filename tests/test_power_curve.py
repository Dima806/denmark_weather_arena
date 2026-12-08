"""The planted curve is correct: cut-in, cubic region, rated plateau, cut-out."""

from __future__ import annotations

import numpy as np

from src.synthetic.power_curve import PowerCurve

CURVE = PowerCurve(cut_in_speed=3.0, rated_speed=13.0, cut_out_speed=25.0, rated_capacity=1.0)


def test_below_cut_in_is_zero() -> None:
    assert np.allclose(CURVE.output([0.0, 1.5, 2.99]), 0.0)


def test_at_cut_in_is_zero() -> None:
    assert CURVE.output([3.0])[0] == 0.0


def test_rated_plateau_is_capacity() -> None:
    assert np.allclose(CURVE.output([13.0, 18.0, 25.0]), 1.0)


def test_above_cut_out_is_zero() -> None:
    assert np.allclose(CURVE.output([25.01, 28.0, 40.0]), 0.0)


def test_cubic_region_is_monotonic_increasing() -> None:
    wind = np.linspace(3.0, 13.0, 60)
    power = CURVE.output(wind)
    assert np.all(np.diff(power) >= -1e-12)


def test_cubic_region_matches_formula() -> None:
    mid = 8.0
    expected = (mid**3 - 3.0**3) / (13.0**3 - 3.0**3)
    assert abs(CURVE.output([mid])[0] - expected) < 1e-9


def test_continuous_at_rated_knot() -> None:
    assert abs(CURVE.output([13.0])[0] - 1.0) < 1e-12
    assert abs(CURVE.output([12.999])[0] - 1.0) < 1e-3
