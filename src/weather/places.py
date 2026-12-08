"""Danish places: 5 regions, major cities, and the big offshore wind sites.

Every built-in place carries its own coordinates, so :func:`resolve` works with **no
network** (asserted in the tests). Danish/English spelling aliases map to the same
place. :func:`geocode_place` is the only networked function here and is optional.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.weather.client import OpenMeteoClient


@dataclass(frozen=True)
class Place:
    """A named point with coordinates."""

    key: str
    name: str
    latitude: float
    longitude: float
    kind: str  # "region" | "city" | "offshore"
    region: str | None = None


_PLACES: tuple[Place, ...] = (
    # Five regions (a representative point each).
    Place("hovedstaden", "Hovedstaden (Capital Region)", 55.676, 12.568, "region"),
    Place("sjaelland", "Sjælland (Zealand)", 55.460, 11.790, "region"),
    Place("syddanmark", "Syddanmark (Southern Denmark)", 55.400, 9.500, "region"),
    Place("midtjylland", "Midtjylland (Central Jutland)", 56.157, 10.210, "region"),
    Place("nordjylland", "Nordjylland (North Jutland)", 57.048, 9.922, "region"),
    # Major cities.
    Place("copenhagen", "København / Copenhagen", 55.676, 12.568, "city", "hovedstaden"),
    Place("aarhus", "Aarhus / Århus", 56.157, 10.210, "city", "midtjylland"),
    Place("odense", "Odense", 55.396, 10.390, "city", "syddanmark"),
    Place("aalborg", "Aalborg / Ålborg", 57.048, 9.922, "city", "nordjylland"),
    Place("esbjerg", "Esbjerg", 55.467, 8.452, "city", "syddanmark"),
    # Major offshore wind sites.
    Place("horns_rev", "Horns Rev (North Sea)", 55.490, 7.840, "offshore"),
    Place("anholt", "Anholt (Kattegat)", 56.600, 11.210, "offshore"),
    Place("kriegers_flak", "Kriegers Flak (Baltic Sea)", 55.000, 13.030, "offshore"),
)

_REGISTRY: dict[str, Place] = {place.key: place for place in _PLACES}

# Danish/English spelling aliases -> canonical key.
_ALIASES: dict[str, str] = {
    "capital": "hovedstaden",
    "capital region": "hovedstaden",
    "zealand": "sjaelland",
    "southern denmark": "syddanmark",
    "south denmark": "syddanmark",
    "central jutland": "midtjylland",
    "central denmark": "midtjylland",
    "north jutland": "nordjylland",
    "northern jutland": "nordjylland",
    "kobenhavn": "copenhagen",
    "koebenhavn": "copenhagen",
    "cph": "copenhagen",
    "arhus": "aarhus",
    "alborg": "aalborg",
    "horns reef": "horns_rev",
    "hornsrev": "horns_rev",
    "kriegers flak": "kriegers_flak",
}


def _normalise(name: str) -> str:
    """Lower-case, strip accents (å→a, ø→o, æ→ae), collapse separators."""
    folded = name.strip().lower().replace("ø", "o").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFKD", folded)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_only.replace("-", " ").replace("_", " ").strip()


def resolve(name: str) -> Place:
    """Resolve a region/city/offshore name or alias to a :class:`Place` (offline)."""
    norm = _normalise(name)
    key = norm.replace(" ", "_")
    if key in _REGISTRY:
        return _REGISTRY[key]
    if norm in _ALIASES:
        return _REGISTRY[_ALIASES[norm]]
    raise KeyError(f"unknown place: {name!r}. Known: {', '.join(sorted(_REGISTRY))}")


def all_places() -> tuple[Place, ...]:
    return _PLACES


def regions() -> list[Place]:
    return [p for p in _PLACES if p.kind == "region"]


def cities() -> list[Place]:
    return [p for p in _PLACES if p.kind == "city"]


def offshore() -> list[Place]:
    return [p for p in _PLACES if p.kind == "offshore"]


def geocode_place(name: str, client: OpenMeteoClient) -> Place:
    """Resolve an arbitrary Danish place name via the keyless geocoding API (networked)."""
    matches = client.geocode(name, count=1, country_code="DK")
    if not matches:
        raise KeyError(f"geocoding found no Danish match for {name!r}")
    top = matches[0]
    return Place(
        key=_normalise(str(top.get("name", name))).replace(" ", "_"),
        name=str(top.get("name", name)),
        latitude=float(top["latitude"]),
        longitude=float(top["longitude"]),
        kind="city",
    )
