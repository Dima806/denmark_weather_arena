"""Standard-library-only, multi-provider weather client.

No third-party dependencies here (``urllib`` + ``json`` only), so this module stays
portable and 3.8+ compatible, exactly like the sample it is modelled on. The network
is reached through a small :class:`Transport` protocol, which a fake implementation
replaces in the offline tests.

Providers
---------
* **Open-Meteo** (default) — keyless. Archive (ERA5 observed history), live forecast,
  archived past forecasts, and geocoding.
* **Visual Crossing** (secondary) — its live timeline needs an API key, so in this
  keyless project it is exercised only offline (its parser is unit-tested with a
  fake response). Open-Meteo is the sole live, keyless provider.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

USER_AGENT = "denmark-weather-arena/0.1 (keyless; open-source; github.com/Dima806)"

# Canonical hourly variable -> Visual Crossing field name (VC has no hub-height wind).
_VC_FIELD = {
    "temperature_2m": "temp",
    "wind_speed_10m": "windspeed",
    "wind_direction_100m": "winddir",
    "cloud_cover": "cloudcover",
    "shortwave_radiation": "solarradiation",
    "surface_pressure": "pressure",
}

# A normalised hourly block: {"time": [...iso...], "<variable>": [floats/None], ...}
HourlyBlock = dict[str, list[Any]]


class WeatherClientError(RuntimeError):
    """Raised when a provider cannot be reached or returns an unusable payload."""


class Transport(Protocol):
    """Fetches and parses JSON from a URL with query parameters."""

    def get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]: ...


class UrllibTransport:
    """The real transport: ``urllib`` with a timeout, a user-agent and retries."""

    def __init__(self, timeout: float = 30.0, retries: int = 3, backoff: float = 1.5) -> None:
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    def get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        query = urllib.parse.urlencode(params, doseq=True)
        full_url = f"{url}?{query}"
        request = urllib.request.Request(full_url, headers={"User-Agent": USER_AGENT})
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = response.read().decode("utf-8")
                parsed: dict[str, Any] = json.loads(payload)
                return parsed
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                last_error = error
                if attempt < self.retries - 1:
                    time.sleep(self.backoff**attempt)
        raise WeatherClientError(f"GET failed after {self.retries} tries: {url}") from last_error


def _extract_hourly(response: dict[str, Any], variables: list[str]) -> HourlyBlock:
    hourly = response.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise WeatherClientError("response has no 'hourly' block with a 'time' axis")
    block: HourlyBlock = {"time": list(hourly["time"])}
    for name in variables:
        if name not in hourly:
            raise WeatherClientError(f"variable '{name}' missing from response")
        block[name] = list(hourly[name])
    return block


class OpenMeteoClient:
    """Keyless Open-Meteo endpoints. All methods return a normalised hourly block."""

    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

    def __init__(self, transport: Transport | None = None) -> None:
        self.transport = transport if transport is not None else UrllibTransport()

    def archive(
        self,
        latitude: float,
        longitude: float,
        start_date: str,
        end_date: str,
        hourly: list[str],
        timezone: str = "UTC",
    ) -> HourlyBlock:
        """Observed hourly history from the ERA5 reanalysis archive."""
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly),
            "timezone": timezone,
            "wind_speed_unit": "ms",
        }
        return _extract_hourly(self.transport.get_json(self.ARCHIVE_URL, params), hourly)

    def forecast(
        self,
        latitude: float,
        longitude: float,
        hourly: list[str],
        forecast_days: int = 16,
        timezone: str = "UTC",
    ) -> HourlyBlock:
        """Live forecast, up to 16 days ahead."""
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(hourly),
            "forecast_days": forecast_days,
            "timezone": timezone,
            "wind_speed_unit": "ms",
        }
        return _extract_hourly(self.transport.get_json(self.FORECAST_URL, params), hourly)

    def historical_forecast(
        self,
        latitude: float,
        longitude: float,
        start_date: str,
        end_date: str,
        hourly: list[str],
        timezone: str = "UTC",
    ) -> HourlyBlock:
        """Archived past forecasts — what was actually forecast for past hours."""
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly),
            "timezone": timezone,
            "wind_speed_unit": "ms",
        }
        response = self.transport.get_json(self.HISTORICAL_FORECAST_URL, params)
        return _extract_hourly(response, hourly)

    def geocode(self, name: str, count: int = 1, country_code: str = "DK") -> list[dict[str, Any]]:
        """Resolve a place name to coordinates (restricted to Denmark by default)."""
        params = {"name": name, "count": count, "language": "en", "format": "json"}
        response = self.transport.get_json(self.GEOCODE_URL, params)
        results = response.get("results") or []
        if country_code:
            results = [r for r in results if r.get("country_code") == country_code]
        return list(results)


class VisualCrossingClient:
    """Secondary provider (offline-tested). Live use needs an API key — see module docs."""

    TIMELINE_URL = (
        "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"
    )

    def __init__(self, transport: Transport | None = None, api_key: str | None = None) -> None:
        self.transport = transport if transport is not None else UrllibTransport()
        self.api_key = api_key

    def timeline(
        self,
        latitude: float,
        longitude: float,
        start_date: str,
        end_date: str,
        hourly: list[str],
    ) -> HourlyBlock:
        """Hourly timeline, normalised to the same variable names as Open-Meteo."""
        location = f"{latitude},{longitude}"
        url = f"{self.TIMELINE_URL}/{location}/{start_date}/{end_date}"
        params: dict[str, Any] = {"unitGroup": "metric", "include": "hours", "contentType": "json"}
        if self.api_key:
            params["key"] = self.api_key
        return _map_visual_crossing(self.transport.get_json(url, params), hourly)


def _map_visual_crossing(response: dict[str, Any], hourly: list[str]) -> HourlyBlock:
    days = response.get("days")
    if not isinstance(days, list):
        raise WeatherClientError("Visual Crossing response has no 'days' array")
    block: HourlyBlock = {"time": []}
    for name in hourly:
        block[name] = []
    for day in days:
        for hour in day.get("hours", []):
            block["time"].append(f"{day.get('datetime')}T{hour.get('datetime', '00:00:00')[:5]}")
            for name in hourly:
                field = _VC_FIELD.get(name)
                block[name].append(hour.get(field) if field else None)
    return block
