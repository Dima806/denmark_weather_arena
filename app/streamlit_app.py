"""Denmark Weather Arena — a small Streamlit app.

Four panels: live Denmark weather, a power-curve lab, model-vs-truth, and the
observed-vs-forecast decomposition. Live panels call the keyless Open-Meteo API and
cache to parquet; the rest run on cached/real data. Run with ``make run``.

Attribution: weather data by Open-Meteo.com (CC BY 4.0, non-commercial).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.config import get_settings
from src.evaluation.decompose import decompose_forecast_error
from src.models import build_features
from src.models.recover import recover_curve, recovery_rmse
from src.models.xgb import make_xgb
from src.synthetic.generate import generation_series
from src.synthetic.power_curve import PowerCurve
from src.visualisation import (
    plot_decomposition,
    plot_power_curve,
    plot_recovery,
    plot_region_map,
)
from src.weather import places
from src.weather.archive import get_observed
from src.weather.client import OpenMeteoClient, WeatherClientError
from src.weather.forecast import make_forecast

ATTRIBUTION = (
    "Weather data by [Open-Meteo.com](https://open-meteo.com) · CC BY 4.0 (non-commercial)"
)

st.set_page_config(page_title="Denmark Weather Arena", page_icon="🌬️", layout="wide")
settings = get_settings()


@st.cache_data(show_spinner=False)
def _observed(place_key: str) -> pd.DataFrame:
    return get_observed(places.resolve(place_key), settings)


def panel_live_weather() -> None:
    st.header("Live Denmark weather")
    options = {p.name: p.key for p in places.all_places()}
    chosen = st.selectbox("Location", list(options))
    place = places.resolve(options[chosen])
    st.caption(f"{place.latitude:.3f}°N, {place.longitude:.3f}°E · {place.kind}")

    if st.button("Fetch current + forecast (live)"):
        try:
            client = OpenMeteoClient()
            block = client.forecast(place.latitude, place.longitude, settings.archive.hourly, 7)
            frame = pd.DataFrame(block)
            st.metric(
                "Next-hour wind @100 m (m/s)", f"{float(frame['wind_speed_100m'].iloc[0]):.1f}"
            )
            st.line_chart(frame.set_index("time")["wind_speed_100m"])
        except WeatherClientError as error:
            st.warning(f"Live fetch failed: {error}")

    st.pyplot(plot_region_map(list(places.all_places())))
    st.caption(ATTRIBUTION)


def panel_power_curve() -> None:
    st.header("Power-curve lab")
    cut_in = st.slider("Cut-in speed (m/s)", 1.0, 6.0, settings.power_curve.cut_in_speed, 0.5)
    rated = st.slider("Rated speed (m/s)", 8.0, 18.0, settings.power_curve.rated_speed, 0.5)
    cut_out = st.slider("Cut-out speed (m/s)", 20.0, 30.0, settings.power_curve.cut_out_speed, 1.0)
    curve = PowerCurve(cut_in, rated, cut_out, settings.power_curve.rated_capacity)
    st.pyplot(plot_power_curve(curve))


def panel_model_vs_truth() -> None:
    st.header("Model vs truth")
    place = places.resolve(settings.sites.flagship)
    curve = PowerCurve(
        settings.power_curve.cut_in_speed,
        settings.power_curve.rated_speed,
        settings.power_curve.cut_out_speed,
        settings.power_curve.rated_capacity,
    )
    try:
        observed = _observed(place.key)
    except WeatherClientError as error:
        st.warning(f"Need cached/live data for {place.name}: {error}")
        return
    target = generation_series(observed, curve, settings)
    model = make_xgb()
    model.fit(build_features(observed), target.to_numpy())
    recovered = recover_curve(model, observed, curve)
    st.pyplot(plot_recovery(recovered))
    st.metric("Curve-recovery RMSE (per-unit)", f"{recovery_rmse(recovered):.4f}")


def panel_observed_vs_forecast() -> None:
    st.header("Observed vs forecast")
    horizon = st.slider("Forecast lead time (hours)", 1, 384, 24, 1)
    place = places.resolve(settings.sites.flagship)
    curve = PowerCurve(
        settings.power_curve.cut_in_speed,
        settings.power_curve.rated_speed,
        settings.power_curve.cut_out_speed,
        settings.power_curve.rated_capacity,
    )
    try:
        observed = _observed(place.key)
    except WeatherClientError as error:
        st.warning(f"Need cached/live data for {place.name}: {error}")
        return
    target = generation_series(observed, curve, settings)
    model = make_xgb()
    model.fit(build_features(observed), target.to_numpy())
    forecast = make_forecast(
        observed, float(horizon), settings, rng=np.random.default_rng(horizon)
    )
    decomposition = decompose_forecast_error(
        model, build_features, observed, forecast, target.to_numpy()
    )
    st.pyplot(
        plot_decomposition(
            decomposition.rmse_observed,
            decomposition.rmse_forecast,
            decomposition.rmse_forecast_component,
        )
    )
    st.caption(
        f"At {horizon} h lead, forecast-weather error is "
        f"{decomposition.error_ratio:.1f}× the observed-weather error. "
        f"Identity residual: {decomposition.identity_max_abs_error:.2e}."
    )


PANELS = {
    "Live weather": panel_live_weather,
    "Power-curve lab": panel_power_curve,
    "Model vs truth": panel_model_vs_truth,
    "Observed vs forecast": panel_observed_vs_forecast,
}


def main() -> None:
    st.sidebar.title("🌬️ Denmark Weather Arena")
    st.sidebar.caption("Your model is fine, the forecast is the problem.")
    choice = st.sidebar.radio("Panel", list(PANELS))
    PANELS[choice]()


main()
