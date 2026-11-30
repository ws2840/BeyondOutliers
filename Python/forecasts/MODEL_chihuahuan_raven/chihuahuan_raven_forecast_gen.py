"""
Chihuahuan Raven forecast: pooled linear regression, no intercept, of the 1-day forward residual return
(data/target/1h_bar.parquet) on the features of chihuahuan_raven_feature_gen.py (feature1.parquet).
PARAMS come from chihuahuan_raven_fit.py, fit on the train period 2019-05-02 <= t < 2025-01-01; 2025 is the test period.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR, ForecastModel

PARAMS = {"res_1h_ema4h": -0.00016437284522167255}


class ChihuahuanRavenForecastModel(ForecastModel):
    def __init__(self, start, end):
        super().__init__("chihuahuan_raven", start, end)
        self._feature = pd.read_parquet(DATA_DIR / "forecasts" / "chihuahuan_raven" / "feature1.parquet")

    def _forecast(self, for_date):
        beta = pd.Series(PARAMS)
        today = self._feature.loc[str(for_date)]
        return today.rename(columns={"ticker": "symbol"}).assign(forecast=today[beta.index] @ beta)


if __name__ == "__main__":
    ChihuahuanRavenForecastModel("2020-01-01", "2025-12-30").gen()
