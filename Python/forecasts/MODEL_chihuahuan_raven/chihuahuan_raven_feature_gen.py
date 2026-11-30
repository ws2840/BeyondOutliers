"""
Chihuahuan Raven feature of stock i at decision time t (10:00..15:00). Lagged residual returns (data/res_lag_returns)
have bar labels 10:00..16:00, 7 per day, with the overnight move in the 10:00 bar.
- res_1h_ema4h: EMA of the stock's hourly residual returns over its bars, half-life 4 hours (short-term reversal).
Z-scored across stocks at each decision time and clipped at +-3; missing values are set to 0.
Selected on the train period (walk-forward validation IC 2020..2024) over res_1h + res_1d, other EMA half-lives
(1h: 2, 7 hours; 1d: 1, 2, 5, 50, 100, 252 days) and trend features (EMA crossovers of the residual price, momentum
skipping the last week, trend efficiency, distance from the 1-year high, pullback), none of which added to it.
Saved to data/forecasts/chihuahuan_raven/feature1.parquet (index ts, columns ticker and res_1h_ema4h).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.feature_gen_api import DATA_DIR, FeatureGen

HALF_LIFE = 4  # hours (bars)
FEATURES = ["res_1h_ema4h"]


class ChihuahuanRavenFeatureGen(FeatureGen):
    def __init__(self, start, end):
        super().__init__("chihuahuan_raven", "feature1", start, end)

    def _feature(self):
        lag = pd.read_parquet(DATA_DIR / "res_lag_returns" / "1h_bar.parquet").reset_index()
        lag = lag.sort_values(["ticker", "ts"], ignore_index=True)
        f = lag[["ts", "ticker"]].assign(
            res_1h_ema4h=lag["ret"].groupby(lag["ticker"]).ewm(halflife=HALF_LIFE).mean().reset_index(level=0, drop=True))
        f = f[f["ts"].dt.date.isin(self._trading_days) & f["ts"].dt.hour.between(10, 15)]
        by_ts = f.groupby("ts")[FEATURES]
        f[FEATURES] = ((f[FEATURES] - by_ts.transform("mean")) / by_ts.transform("std")).clip(-3, 3).fillna(0.0)
        return f[["ts", "ticker", *FEATURES]].set_index("ts").sort_index(kind="stable")


if __name__ == "__main__":
    ChihuahuanRavenFeatureGen("2018-05-01", "2025-12-31").gen()
