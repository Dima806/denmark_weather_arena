"""Readable, colourblind-safe figures (matplotlib) plus small output helpers.

The palette is a validated categorical set (blue, orange, aqua, …); scatter plots use
at most the first three slots, which clear the colourblind all-pairs gate. Charts carry
units, concise titles, recessive grids, direct labels, and a legend only when needed.
Figures save to ``outputs/figures`` and numbers save to ``outputs/data`` as JSON, so a
notebook's visual and numeric results are both on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.config import Settings, get_settings
from src.synthetic.power_curve import PowerCurve

# Validated categorical palette (fixed order) + chrome, from the data-viz reference.
PALETTE: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
OBSERVED = "#257de0"  # observed / model share
FORECAST = "#ec4647"  # forecast / the problem
TRUTH = "#191919"


def set_style() -> None:
    """Apply the project's matplotlib style (readable type, recessive chrome)."""
    plt.rcParams.update(
        {
            "figure.figsize": (9.2, 5.2),
            "figure.dpi": 120,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


set_style()


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def save_json(obj: Any, name: str, settings: Settings | None = None) -> Path:
    """Write textual/numerical results to ``outputs/data/<name>.json``."""
    settings = settings if settings is not None else get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    path = settings.data_dir / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    return path


def save_fig(fig: Figure, name: str, settings: Settings | None = None) -> Path:
    """Write a figure to ``outputs/figures/<name>.png``."""
    settings = settings if settings is not None else get_settings()
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    path = settings.figures_dir / f"{name}.png"
    fig.savefig(path)
    return path


def _finish(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.margins(x=0.01)


def _as_naive(time: pd.Index) -> pd.DatetimeIndex:
    """Drop the timezone for clean date-axis rendering (keeps UTC wall time)."""
    index = pd.DatetimeIndex(time)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index


def _format_time_axis(ax: Any) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_power_curve(curve: PowerCurve, wind_max: float = 28.0) -> Figure:
    """The planted turbine power curve with its cut-in / rated / cut-out knots."""
    wind = np.linspace(0.0, wind_max, 400)
    fig, ax = plt.subplots()
    ax.plot(wind, curve.output(wind), color=OBSERVED, label="planted power curve")
    for speed, text in [
        (curve.cut_in_speed, "cut-in"),
        (curve.rated_speed, "rated"),
        (curve.cut_out_speed, "cut-out"),
    ]:
        ax.axvline(speed, color=AXIS, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.annotate(
            f"{text}\n{speed:g} m/s",
            xy=(speed, 0.5),
            xytext=(4, 0),
            textcoords="offset points",
            color=INK_SOFT,
            fontsize=10,
            va="center",
        )
    _finish(
        ax, "The planted power curve", "wind speed at hub height (m/s)", "generation (per-unit)"
    )
    ax.set_ylim(-0.03, 1.08)
    fig.tight_layout()
    return fig


def plot_timeseries(
    time: pd.Index,
    series: dict[str, np.ndarray],
    title: str,
    ylabel: str,
) -> Figure:
    """One or more aligned series over time (direct-labelled at their right end)."""
    fig, ax = plt.subplots()
    naive = _as_naive(time)
    for i, name in enumerate(series):
        colour = PALETTE[i % len(PALETTE)]
        ax.plot(naive, series[name], color=colour, linewidth=1.6, label=name)
        ax.annotate(
            name,
            xy=(1.0, series[name][-1]),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            color=colour,
            fontsize=10,
            va="center",
        )
    _finish(ax, title, "time", ylabel)
    _format_time_axis(ax)
    fig.tight_layout()
    return fig


def plot_wind_and_generation(
    time: pd.Index,
    wind: np.ndarray,
    generation: np.ndarray,
    title: str,
) -> Figure:
    """Two stacked panels (shared time axis): wind on top, generation below."""
    fig, (ax_wind, ax_gen) = plt.subplots(2, 1, sharex=True, figsize=(9.8, 6.0))
    naive = _as_naive(time)
    ax_wind.plot(naive, wind, color=PALETTE[0], linewidth=1.5)
    ax_wind.set_ylabel("wind @100 m (m/s)")
    ax_wind.set_title(title, pad=12)
    ax_gen.plot(naive, generation, color=PALETTE[2], linewidth=1.5)
    ax_gen.set_ylabel("generation (per-unit)")
    ax_gen.set_xlabel("time")
    ax_gen.set_ylim(-0.03, 1.08)
    for axis in (ax_wind, ax_gen):
        axis.grid(color=GRID, linewidth=0.9)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    _format_time_axis(ax_gen)
    fig.tight_layout()
    return fig


def plot_wind_vs_generation(wind: np.ndarray, generation: np.ndarray, curve: PowerCurve) -> Figure:
    """Every real hour (wind, generation) with the planted curve showing through."""
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.scatter(wind, generation, s=6, alpha=0.08, color=PALETTE[0], edgecolors="none")
    grid = np.linspace(0.0, float(np.nanmax(wind)), 300)
    ax.plot(grid, curve.output(grid), color=TRUTH, linewidth=2.6)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=PALETTE[0],
            markersize=9,
            label="real hours",
        ),
        Line2D([0], [0], color=TRUTH, linewidth=2.6, label="planted curve"),
    ]
    _finish(
        ax,
        "Real wind, synthetic generation: the planted curve shows through",
        "wind speed @100 m (m/s)",
        "generation (per-unit)",
    )
    ax.set_ylim(-0.03, 1.12)
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    return fig


def plot_decomposition_timeseries(
    time: pd.Index,
    y_true: np.ndarray,
    pred_observed: np.ndarray,
    pred_forecast: np.ndarray,
) -> Figure:
    """Same model, two inputs: observed-weather prediction tracks truth; forecast drifts."""
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    naive = _as_naive(time)
    ax.plot(naive, y_true, color=TRUTH, linewidth=1.9, label="actual")
    ax.plot(
        naive, pred_observed, color=OBSERVED, linewidth=1.6, label="predicted on observed weather"
    )
    ax.plot(
        naive,
        pred_forecast,
        color=FORECAST,
        linewidth=1.6,
        label="predicted on day-ahead forecast",
    )
    _finish(ax, "Same model, two inputs", "time", "generation (per-unit)")
    _format_time_axis(ax)
    ax.set_ylim(-0.03, 1.12)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_crps_vs_horizon(frame: pd.DataFrame) -> Figure:
    """CRPS of the forecast-driven predictive distribution vs lead time (log-x)."""
    fig, ax = plt.subplots()
    ax.plot(frame["horizon_hours"], frame["crps"], color=FORECAST, marker="o", markersize=6)
    ax.set_xscale("log")
    ax.set_xticks([1, 6, 24, 72, 168, 384])
    ax.set_xticklabels(["1 h", "6 h", "1 d", "3 d", "7 d", "16 d"])
    _finish(
        ax,
        "A forecast is a distribution: CRPS grows with lead time",
        "forecast lead time",
        "CRPS (per-unit)",
    )
    fig.tight_layout()
    return fig


def plot_recovery(recovered: pd.DataFrame) -> Figure:
    """Model-recovered curve vs the planted truth."""
    fig, ax = plt.subplots()
    ax.plot(
        recovered["wind_speed"],
        recovered["planted"],
        color=TRUTH,
        linewidth=2.4,
        label="planted truth",
    )
    ax.plot(
        recovered["wind_speed"],
        recovered["predicted"],
        color=OBSERVED,
        linewidth=2.0,
        linestyle=(0, (5, 2)),
        label="model (recovered)",
    )
    _finish(
        ax, "The model recovers the planted curve", "wind speed (m/s)", "generation (per-unit)"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> Figure:
    """Predicted vs actual density (hexbin) with the 45° line."""
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.hexbin(y_true, y_pred, gridsize=45, cmap="Blues", mincnt=1)
    lims = [float(np.nanmin(y_true)), float(np.nanmax(y_true))]
    ax.plot(lims, lims, color=INK_SOFT, linewidth=1.3, linestyle=(0, (4, 3)))
    _finish(ax, title, "actual (per-unit)", "predicted (per-unit)")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def plot_skill_scores(arena: pd.DataFrame, baseline: str = "climatology") -> Figure:
    """Skill vs a baseline for every model (bars; baselines sit near zero)."""
    column = f"skill_vs_{baseline}"
    frame = arena.sort_values(column)
    colours = [FORECAST if value <= 0 else OBSERVED for value in frame[column]]
    fig, ax = plt.subplots()
    bars = ax.barh(frame["model"], frame[column], color=colours, height=0.64)
    for bar, value in zip(bars, frame[column], strict=False):
        ax.annotate(
            f"{value:.2f}",
            xy=(value, bar.get_y() + bar.get_height() / 2),
            xytext=(4 if value >= 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha="left" if value >= 0 else "right",
            color=INK_SOFT,
            fontsize=10,
        )
    ax.axvline(0.0, color=AXIS, linewidth=1.2)
    low = min(0.0, float(frame[column].min()))
    high = max(0.0, float(frame[column].max()))
    ax.set_xlim(low - 0.14, high + 0.12)
    _finish(ax, f"Skill score vs {baseline}", "skill (1 − error/baseline)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_observed_vs_forecast(observed: np.ndarray, forecast: np.ndarray, label: str) -> Figure:
    """Scatter of a forecast weather variable against the observed value."""
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(observed, forecast, s=9, alpha=0.25, color=OBSERVED, edgecolors="none")
    lims = [float(np.nanmin(observed)), float(np.nanmax(observed))]
    ax.plot(
        lims, lims, color=INK_SOFT, linewidth=1.3, linestyle=(0, (4, 3)), label="perfect forecast"
    )
    _finish(
        ax, f"Day-ahead forecast vs observed: {label}", f"observed {label}", f"forecast {label}"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_decomposition(
    rmse_observed: float,
    rmse_forecast: float,
    rmse_forecast_component: float,
) -> Figure:
    """The headline bars: error on observed weather vs on forecast weather."""
    labels = ["observed weather\n(model's share)", "forecast weather\n(what ships)"]
    values = [rmse_observed, rmse_forecast]
    colours = [OBSERVED, FORECAST]
    fig, ax = plt.subplots()
    bars = ax.bar(labels, values, color=colours, width=0.6)
    for bar, value in zip(bars, values, strict=False):
        ax.annotate(
            f"{value:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=11,
            fontweight="bold",
        )
    ratio = rmse_forecast / rmse_observed if rmse_observed else float("nan")
    _finish(
        ax, f"The forecast is the problem (×{ratio:.1f} error)", "", "RMSE (per-unit generation)"
    )
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(values) * 1.18)
    fig.tight_layout()
    return fig


def plot_horizon(horizon: pd.DataFrame, climatology_rmse: float | None = None) -> Figure:
    """RMSE vs forecast lead time (log-x), approaching the climatology line far out."""
    fig, ax = plt.subplots()
    ax.plot(
        horizon["horizon_hours"],
        horizon["rmse"],
        color=FORECAST,
        marker="o",
        markersize=6,
        label="forecast-driven error",
    )
    if climatology_rmse is not None:
        ax.axhline(
            climatology_rmse,
            color=INK_SOFT,
            linewidth=1.4,
            linestyle=(0, (5, 3)),
            label="climatology baseline",
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 6, 24, 72, 168, 384])
    ax.set_xticklabels(["1 h", "6 h", "1 d", "3 d", "7 d", "16 d"])
    _finish(ax, "Error grows with forecast lead time", "forecast lead time", "RMSE (per-unit)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_feature_importance(importance: pd.DataFrame, top: int = 10) -> Figure:
    """Permutation importance (bars), highest at the top."""
    frame = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots()
    ax.barh(frame["feature"], frame["importance"], color=OBSERVED, height=0.66)
    _finish(ax, "What actually drives the target", "permutation importance", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_region_map(points: list[Any], values: dict[str, float] | None = None) -> Figure:
    """Weather sites across Denmark (lon/lat scatter with staggered, non-overlapping labels)."""
    fig, ax = plt.subplots(figsize=(7.9, 6.9))
    kind_colour = {"region": PALETTE[2], "city": PALETTE[0], "offshore": PALETTE[1]}
    seen: set[str] = set()
    for i, place in enumerate(points):
        colour = kind_colour.get(place.kind, INK_SOFT)
        size = 170.0 if values is None else 70.0 + 900.0 * values.get(place.key, 0.0)
        label = place.kind if place.kind not in seen else None
        seen.add(place.kind)
        ax.scatter(
            place.longitude,
            place.latitude,
            s=size,
            color=colour,
            alpha=0.9,
            edgecolors="white",
            linewidths=1.3,
            label=label,
            zorder=3,
        )
        offset_x, align = (-9, "right") if place.longitude > 11.9 else (9, "left")
        offset_y = 8 if i % 2 == 0 else -15
        ax.annotate(
            place.name.split(" (")[0].split(" / ")[0],
            xy=(place.longitude, place.latitude),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=align,
            fontsize=9.5,
            color=INK,
            zorder=4,
        )
    _finish(ax, "Weather sites across Denmark", "longitude (°E)", "latitude (°N)")
    ax.legend(loc="lower left", title="site type")
    ax.set_xlim(6.6, 13.9)
    ax.set_ylim(54.4, 57.9)
    fig.tight_layout()
    return fig


def plot_region_comparison(frame: pd.DataFrame, value_col: str, title: str, xlabel: str) -> Figure:
    """Horizontal bars comparing regions/sites on one metric."""
    ordered = frame.sort_values(value_col)
    fig, ax = plt.subplots()
    ax.barh(ordered["site"], ordered[value_col], color=OBSERVED, height=0.66)
    for y, value in enumerate(ordered[value_col]):
        ax.annotate(
            f"{value:.2f}",
            xy=(value, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=INK_SOFT,
            fontsize=10,
        )
    _finish(ax, title, xlabel, "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_prediction_intervals(
    time: pd.Index,
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    z: float = 1.28,
) -> Figure:
    """A forecast is a distribution: point prediction with an ~80% band vs the truth."""
    fig, ax = plt.subplots()
    naive = _as_naive(time)
    ax.fill_between(
        naive,
        np.clip(mu - z * sigma, 0.0, 1.0),
        np.clip(mu + z * sigma, 0.0, 1.0),
        color=FORECAST,
        alpha=0.18,
        linewidth=0,
        label="~80% interval",
    )
    ax.plot(naive, mu, color=FORECAST, linewidth=1.8, label="forecast-driven prediction")
    ax.plot(naive, y_true, color=TRUTH, linewidth=1.4, label="actual")
    _finish(ax, "Ship a range, not a point", "time", "generation (per-unit)")
    _format_time_axis(ax)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig
