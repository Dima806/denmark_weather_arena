"""Live, keyless API sanity checks. Gated behind DK_LIVE=1 — CI never runs these."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.weather import places
from src.weather.client import OpenMeteoClient

pytestmark = pytest.mark.skipif(
    os.environ.get("DK_LIVE") != "1", reason="live keyless API test; set DK_LIVE=1 to run"
)


def _clean(values: list[object]) -> np.ndarray:
    return np.array([float(v) for v in values if v is not None], dtype=float)


def test_live_archive_in_sane_ranges() -> None:
    client = OpenMeteoClient()
    place = places.resolve("copenhagen")
    block = client.archive(
        place.latitude,
        place.longitude,
        "2023-01-01",
        "2023-01-07",
        ["wind_speed_100m", "temperature_2m"],
    )
    assert len(block["time"]) > 24 * 6
    wind = _clean(block["wind_speed_100m"])
    temp = _clean(block["temperature_2m"])
    assert (wind >= 0).all() and wind.max() < 70.0
    assert (temp > -40.0).all() and (temp < 45.0).all()


def test_live_forecast_available() -> None:
    client = OpenMeteoClient()
    place = places.resolve("horns_rev")
    block = client.forecast(place.latitude, place.longitude, ["wind_speed_100m"], forecast_days=3)
    wind = _clean(block["wind_speed_100m"])
    assert wind.size > 24
    assert (wind >= 0).all() and wind.max() < 70.0


def test_live_geocoding_denmark() -> None:
    client = OpenMeteoClient()
    results = client.geocode("Odense", count=1)
    assert results
    assert results[0]["country_code"] == "DK"
