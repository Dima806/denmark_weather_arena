"""Both providers parse offline, via a fake transport + fixtures (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.weather.client import OpenMeteoClient, VisualCrossingClient

FIXTURES = Path(__file__).resolve().parent.parent / "data" / "fixtures"


def _load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeTransport:
    """Returns a canned payload and counts calls — the sample's offline pattern."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls = 0

    def get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return self.payload


def test_openmeteo_archive_parses() -> None:
    fake = FakeTransport(_load("openmeteo_archive.json"))
    client = OpenMeteoClient(transport=fake)
    block = client.archive(
        55.0, 12.0, "2023-01-01", "2023-01-01", ["wind_speed_100m", "temperature_2m"]
    )
    assert block["time"][0] == "2023-01-01T00:00"
    assert len(block["wind_speed_100m"]) == len(block["time"]) == 5
    assert "temperature_2m" in block
    assert fake.calls == 1


def test_visualcrossing_parses_to_canonical_names() -> None:
    fake = FakeTransport(_load("visualcrossing_timeline.json"))
    client = VisualCrossingClient(transport=fake)
    block = client.timeline(
        55.0, 12.0, "2023-01-01", "2023-01-01", ["temperature_2m", "wind_speed_10m", "cloud_cover"]
    )
    assert len(block["time"]) == 3
    assert len(block["temperature_2m"]) == len(block["time"])
    assert block["wind_speed_10m"][0] == 26.0


def test_geocode_restricts_to_denmark() -> None:
    fake = FakeTransport(_load("openmeteo_geocode.json"))
    client = OpenMeteoClient(transport=fake)
    results = client.geocode("Aarhus", count=2)
    assert len(results) == 1
    assert results[0]["country_code"] == "DK"
