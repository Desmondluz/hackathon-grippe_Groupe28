from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


@dataclass
class ForecastOutput:
    history: pd.DataFrame
    forecast: pd.DataFrame
    model: LinearRegression
    r2: Optional[float]


def forecast_coverage(
    df: pd.DataFrame,
    value_col: str,
    year_col: str,
    *,
    horizon: int = 2,
    min_points: int = 3,
) -> Optional[ForecastOutput]:
    """Fit a simple linear model on yearly averages and predict future coverage.

    The function aggregates the provided dataframe by `year_col` before fitting a
    straight-line trend (ordinary least squares). Predictions are clipped between
    0 and 100 to keep the output in a plausible coverage range.
    """
    if year_col not in df.columns or value_col not in df.columns:
        return None

    work = df[[year_col, value_col]].copy()
    work[year_col] = pd.to_numeric(work[year_col], errors="coerce")
    work[value_col] = pd.to_numeric(
        work[value_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )
    work = work.dropna(subset=[year_col, value_col])

    if work.empty:
        return None

    agg = (
        work.groupby(year_col)[value_col]
        .mean()
        .reset_index()
        .sort_values(year_col)
    )

    if len(agg) < min_points:
        return None

    X = agg[[year_col]].to_numpy()
    y = agg[value_col].to_numpy()

    model = LinearRegression()
    model.fit(X, y)

    r2 = model.score(X, y) if len(agg) > 1 else None
    last_year = int(agg[year_col].max())
    future_years = np.arange(last_year + 1, last_year + 1 + horizon, dtype=int)
    preds = model.predict(future_years.reshape(-1, 1))
    preds = np.clip(preds, 0, 100)  # Coverage should stay between 0 and 100%

    forecast = pd.DataFrame({
        year_col: future_years,
        value_col: preds,
    })

    return ForecastOutput(history=agg, forecast=forecast, model=model, r2=r2)

