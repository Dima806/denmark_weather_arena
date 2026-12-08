"""denmark_weather_arena: real keyless Denmark weather + a planted synthetic target.

A weather-driven ML arena. The covariates are real Danish weather pulled from a
keyless API and cached to parquet; the target is synthetic by design (a planted
turbine power curve), so the error can be split into the model's share and the
forecast's share. See .claude/CLAUDE.md for the full thesis.
"""

__version__ = "0.1.0"
