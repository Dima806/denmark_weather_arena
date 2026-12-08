"""The PLANTED turbine power curve — the synthetic target's known truth.

Four regions, from first principles:

* below ``cut_in_speed`` the turbine makes nothing;
* between cut-in and ``rated_speed`` output rises with the **cube** of wind speed;
* between rated and ``cut_out_speed`` output is flat at ``rated_capacity``;
* above cut-out the turbine shuts off (zero).

Because this function is known exactly, a model's error can later be split into the
part it owns and the part the forecast owns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def power_curve(
    wind_speed: ArrayLike,
    cut_in_speed: float,
    rated_speed: float,
    cut_out_speed: float,
    rated_capacity: float = 1.0,
) -> NDArray[np.float64]:
    """Map wind speed (m/s) to generation (per-unit of ``rated_capacity``)."""
    wind = np.asarray(wind_speed, dtype=np.float64)
    out = np.zeros_like(wind)

    cubic = (wind >= cut_in_speed) & (wind < rated_speed)
    span = rated_speed**3 - cut_in_speed**3
    out[cubic] = rated_capacity * (wind[cubic] ** 3 - cut_in_speed**3) / span

    plateau = (wind >= rated_speed) & (wind <= cut_out_speed)
    out[plateau] = rated_capacity

    # above cut-out stays zero
    return out


@dataclass(frozen=True)
class PowerCurve:
    """Parameterised power curve with a convenient :meth:`output`."""

    cut_in_speed: float
    rated_speed: float
    cut_out_speed: float
    rated_capacity: float = 1.0

    def output(self, wind_speed: ArrayLike) -> NDArray[np.float64]:
        return power_curve(
            wind_speed,
            self.cut_in_speed,
            self.rated_speed,
            self.cut_out_speed,
            self.rated_capacity,
        )
