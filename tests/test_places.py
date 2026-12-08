"""The 5 regions, cities, and offshore sites resolve with NO network; aliases map."""

from __future__ import annotations

import pytest

from src.weather import places


def test_counts() -> None:
    assert len(places.regions()) == 5
    assert len(places.offshore()) == 3
    assert len(places.all_places()) == 13


def test_builtins_resolve_offline() -> None:
    for place in places.all_places():
        assert places.resolve(place.key).key == place.key


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Copenhagen", "copenhagen"),
        ("København", "copenhagen"),
        ("CPH", "copenhagen"),
        ("Aarhus", "aarhus"),
        ("Århus", "aarhus"),
        ("Aalborg", "aalborg"),
        ("Ålborg", "aalborg"),
        ("Zealand", "sjaelland"),
        ("Horns Rev", "horns_rev"),
        ("Kriegers Flak", "kriegers_flak"),
    ],
)
def test_aliases(name: str, expected: str) -> None:
    assert places.resolve(name).key == expected


def test_coordinates_are_in_denmark() -> None:
    for place in places.all_places():
        assert 54.0 < place.latitude < 58.5
        assert 7.0 < place.longitude < 15.5


def test_unknown_place_raises() -> None:
    with pytest.raises(KeyError):
        places.resolve("Narnia")
