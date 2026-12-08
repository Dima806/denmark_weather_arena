"""The honest baselines every forecast must beat: persistence and climatology.

Results are reported as skill scores against these, not as raw error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def persistence_forecast(target: pd.Series, lag_hours: int = 24) -> pd.Series:
    """Tomorrow equals today: shift the target forward by ``lag_hours``."""
    shifted = target.shift(lag_hours).to_numpy()
    return pd.Series(shifted, index=target.index, name="persistence")


def climatology_forecast(train_target: pd.Series, index: pd.Index) -> pd.Series:
    """The seasonal/diurnal average: mean by (month, hour-of-day) from the training target."""
    train = train_target.dropna()
    train_index = pd.DatetimeIndex(train.index)
    table = train.groupby([train_index.month, train_index.hour]).mean()

    query = pd.DatetimeIndex(index)
    lookup = pd.MultiIndex.from_arrays([query.month, query.hour])
    values = table.reindex(lookup).to_numpy(dtype=np.float64)
    overall = float(train.mean())
    values = np.where(np.isnan(values), overall, values)
    return pd.Series(values, index=index, name="climatology")
