"""Typed settings loaded from ``config/settings.yaml`` (pydantic + pyyaml).

All tunables — places, power-curve params, horizons, seeds, cache paths — live in
the YAML and are read through :func:`get_settings`; nothing is hard-coded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"


class Paths(BaseModel):
    cache_dir: str
    fixtures_dir: str
    figures_dir: str
    data_dir: str


class Sites(BaseModel):
    modelling: list[str]
    flagship: str
    regions: list[str]


class Archive(BaseModel):
    start_date: str
    end_date: str
    timezone: str
    hourly: list[str]


class PowerCurve(BaseModel):
    cut_in_speed: float
    rated_speed: float
    cut_out_speed: float
    rated_capacity: float


class Generate(BaseModel):
    noise_sd: float
    outage_rate: float
    seed: int


class Demand(BaseModel):
    base_mw: float
    hdd_base_c: float
    cdd_base_c: float
    hdd_coef_mw_per_degc: float
    cdd_coef_mw_per_degc: float
    daylight_coef_mw_per_hour: float
    noise_sd_mw: float


class Forecast(BaseModel):
    tau_hours: float
    noise_frac: float
    ar_rho: float
    max_horizon_hours: int
    seed: int


class Split(BaseModel):
    test_frac: float


class Settings(BaseModel):
    seed: int
    paths: Paths
    sites: Sites
    archive: Archive
    power_curve: PowerCurve
    generate: Generate
    demand: Demand
    forecast: Forecast
    horizons_hours: list[int]
    split: Split

    def _resolve(self, raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def cache_dir(self) -> Path:
        return self._resolve(self.paths.cache_dir)

    @property
    def fixtures_dir(self) -> Path:
        return self._resolve(self.paths.fixtures_dir)

    @property
    def figures_dir(self) -> Path:
        return self._resolve(self.paths.figures_dir)

    @property
    def data_dir(self) -> Path:
        return self._resolve(self.paths.data_dir)


@lru_cache(maxsize=4)
def get_settings(path: str | None = None) -> Settings:
    """Load and validate settings from YAML (cached)."""
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    return Settings.model_validate(data)
