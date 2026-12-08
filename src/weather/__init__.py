"""The real, keyless Denmark weather data layer.

Standard-library-only HTTP client (Open-Meteo default, Visual Crossing secondary),
Danish places with aliases and geocoding, the observed-history (ERA5) and forecast
endpoints, and a parquet cache so notebooks and CI are reproducible and the API is
not hammered.
"""
