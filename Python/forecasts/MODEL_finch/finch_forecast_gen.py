"""
Finch forecast: the equal-weight mean of the five z-scored members of finch_feature_gen.py (feature1.parquet), put in
return units by one pooled no-intercept OLS on the 1-day forward residual return (data/target/1h_bar.parquet):
    forecast_{i,t} = scale * mean_k z_{k,i,t}.
PARAMS come from finch_fit.py. The slope uses labels fully realized before 2025-01-01.
The file applies this same development-period slope to the historical rows and the 2025 test rows.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import ForecastModel
from forecasts.MODEL_finch.finch_feature_gen import load_features

PARAMS = {
    "features": ["mid_anchor", "rank_pressure", "path", "book", "quality"],
    "scale": 0.0002606045012881103,
}


class FinchForecastModel(ForecastModel):
    def __init__(self, start, end):
        super().__init__("finch", start, end)
        self._feature = load_features()

    def _forecast(self, for_date):
        today = self._feature.loc[str(for_date)]
        forecast = PARAMS["scale"] * today[PARAMS["features"]].astype("float64").mean(axis=1)
        return today.rename(columns={"ticker": "symbol"}).assign(forecast=forecast)


if __name__ == "__main__":
    FinchForecastModel("2020-01-01", "2025-12-30").gen()
