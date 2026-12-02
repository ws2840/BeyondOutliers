"""
Selkirk forecast: an IC-weighted composite of the features of selkirk_feature_gen.py (feature1..3.parquet), put in
return units by one pooled no-intercept OLS on the 1-day forward residual return (data/target/1h_bar.parquet):
    forecast_{i,t} = scale * sum_k weight_k z_{k,i,t}.
PARAMS come from selkirk_fit.py, fit on the train period 2019-05-02 <= t < 2025-01-01; 2025 is the test period.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import ForecastModel
from forecasts.MODEL_selkirk.selkirk_feature_gen import load_features

PARAMS = {
    "weights": {
        "abn_vol": 0.08830708058918209,
        "spread_shock": 0.06034558980220354,
        "ivol_20d": 0.09295573624348458,
        "resmom_12_1": 0.06846041977219745,
        "clv_orth": 0.12202912869091079,
        "ivol_ff3_21d": 0.13063012607052368,
        "qmj": 0.08433567367554605,
        "qmj_growth": 0.10938801971433214,
        "ebit_bev": 0.07670385775640544,
        "ni_be": 0.05631296482813883,
        "prc_highprc_252d": 0.11053140285707543,
    },
    "scale": 0.00010930003892505044,
}


class SelkirkForecastModel(ForecastModel):
    def __init__(self, start, end):
        super().__init__("selkirk", start, end)
        self._feature = load_features()

    def _forecast(self, for_date):
        weights = pd.Series(PARAMS["weights"])
        today = self._feature.loc[str(for_date)]
        forecast = PARAMS["scale"] * (today[weights.index].astype("float64") @ weights)
        return today.rename(columns={"ticker": "symbol"}).assign(forecast=forecast)


if __name__ == "__main__":
    SelkirkForecastModel("2020-01-01", "2025-12-30").gen()
