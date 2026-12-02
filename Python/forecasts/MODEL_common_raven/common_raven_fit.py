"""
Common Raven fit on the train period 2019-05-02 <= t < 2025-01-01 (2025 is the test period, not used here):
pooled no-intercept multiple linear regression of the 1-day forward residual return on the features of
common_raven_feature_gen.py, weighted by residual risk (1 / specific variance, data/specific_risk, known at the start of
the day), with the target winsorized at +-5 specific vols (earnings jumps). The coefficients are copied into PARAMS in
common_raven_forecast_gen.py. t-stats: clustered by day (a day's six targets overlap almost entirely), and Fama-MacBeth
(one cross-sectional WLS per decision time, averaged by day, Newey-West 5 lags, as in the selection).
Walk-forward validation: each year 2020..2024 predicted by a fit on earlier train years; the daily IC is the mean
over the day's decision times of the cross-sectional correlation of forecast and (raw) target, Newey-West t (5 lags).
A target on day d ends at the same time on the next trading day, so the targets of a fit stop before the last trading
day before its cutoff.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR
from forecasts.MODEL_common_raven.common_raven_feature_gen import FEATURES

TRAIN_START = date(2019, 5, 2)
TEST_START = date(2025, 1, 1)
VALIDATION_YEARS = range(2020, 2025)
WINSOR = 5  # specific vols


def fit():
    """Returns (coefficients and t-stats, daily walk-forward validation IC)."""
    feature = pd.read_parquet(DATA_DIR / "forecasts" / "common_raven" / "feature1.parquet")
    target = pd.read_parquet(DATA_DIR / "target" / "1h_bar.parquet")
    vol = pd.concat([pd.read_parquet(p).assign(date=pd.Timestamp(p.stem).date())
                     for p in (DATA_DIR / "specific_risk").glob("*.parquet")]).reset_index()
    days = np.unique(feature.index.date)

    def last_day_before(cutoff):
        return days[days < cutoff][-1]

    def nw(series):
        return sm.OLS(series, np.ones(len(series))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    data = feature.reset_index().merge(target.reset_index(), on=["ts", "ticker"])
    data["date"] = data["ts"].dt.date
    data = data.merge(vol, on=["date", "ticker"])
    train = data[(data["date"] >= TRAIN_START) & (data["date"] < last_day_before(TEST_START))].sort_values("ts", ignore_index=True)
    weight = 1 / train["specific_vol"] ** 2
    y = train["ret"].clip(-WINSOR * train["specific_vol"], WINSOR * train["specific_vol"])

    clustered = sm.WLS(y, train[FEATURES], weights=weight).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(train["date"])[0]})
    cross = train.assign(y=y, w=weight).groupby("ts").apply(lambda g: sm.WLS(g["y"], g[FEATURES], weights=g["w"]).fit().params)
    daily = cross.groupby(cross.index.date).mean()
    result = pd.DataFrame({"coefficient": clustered.params, "t clustered by day": clustered.tvalues,
                           "t Fama-MacBeth": [nw(daily[name]).tvalues.iloc[0] for name in FEATURES]})

    validation = []
    for year in VALIDATION_YEARS:
        rows = train["date"] < last_day_before(date(year, 1, 1))
        beta = sm.WLS(y[rows], train.loc[rows, FEATURES], weights=weight[rows]).fit().params
        test = train[(train["date"] >= date(year, 1, 1)) & (train["date"] < date(year + 1, 1, 1))]
        ic = test.assign(forecast=test[FEATURES] @ beta).groupby("ts")[["forecast", "ret"]].apply(
            lambda g: g["forecast"].corr(g["ret"]))
        validation.append(ic.groupby(ic.index.date).mean())
    validation = pd.concat(validation)

    print(f"fit on {train['ts'].min().date()}..{train['ts'].max().date()}, {len(train):,} rows")
    print(result.to_string())
    print(f"walk-forward validation IC {validation.mean():.4f} (Newey-West t {nw(validation).tvalues.iloc[0]:.2f}), by year",
          validation.groupby(pd.to_datetime(validation.index).year).mean().round(4).to_dict())
    print("PARAMS =", {name: float(value) for name, value in clustered.params.items()})
    return result, validation


if __name__ == "__main__":
    fit()
