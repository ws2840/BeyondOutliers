"""
Common Raven forecast: pooled multiple linear regression weighted by residual risk, no intercept, of the 1-day forward
residual return (data/target/1h_bar.parquet) on the features of common_raven_feature_gen.py (feature1.parquet).
PARAMS come from common_raven_fit.py, fit on the train period 2019-05-02 <= t < 2025-01-01; 2025 is the test period.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR, ForecastModel

PARAMS = {"rev_spr": -0.012446654659554284, "sue_a": 0.005116962827219415}


class CommonRavenForecastModel(ForecastModel):
    def __init__(self, start, end):
        super().__init__("common_raven", start, end)
        self._feature = pd.read_parquet(DATA_DIR / "forecasts" / "common_raven" / "feature1.parquet")

    def _forecast(self, for_date):
        beta = pd.Series(PARAMS)
        today = self._feature.loc[str(for_date)]
        return today.rename(columns={"ticker": "symbol"}).assign(forecast=today[beta.index] @ beta)


if __name__ == "__main__":
    CommonRavenForecastModel("2019-05-02", "2025-12-30").gen()
