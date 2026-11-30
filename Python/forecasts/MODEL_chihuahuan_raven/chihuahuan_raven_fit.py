"""
Chihuahuan Raven fit on the train period 2019-05-02 <= t < 2025-01-01 (2025 is the test period, not used here):
pooled no-intercept OLS (statsmodels) of the 1-day forward residual return on the features of
chihuahuan_raven_feature_gen.py. The coefficients are copied into PARAMS in chihuahuan_raven_forecast_gen.py.
Fama-MacBeth: one cross-sectional OLS per decision time, averaged by day, Newey-West t (5 lags) on the daily series,
since a day's six targets overlap almost entirely and consecutive days overlap. Walk-forward validation IC: each year
2020..2024 predicted by an OLS fit on earlier train years. A target on day d ends at the same time on the next trading
day, so the targets of a fit stop before the last trading day before its cutoff.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR
from forecasts.MODEL_chihuahuan_raven.chihuahuan_raven_feature_gen import FEATURES

TRAIN_START = date(2019, 5, 2)
TEST_START = date(2025, 1, 1)
VALIDATION_YEARS = range(2020, 2025)


def fit():
    """Returns (coefficients and t-stats, daily walk-forward validation IC)."""
    feature = pd.read_parquet(DATA_DIR / "forecasts" / "chihuahuan_raven" / "feature1.parquet")
    target = pd.read_parquet(DATA_DIR / "target" / "1h_bar.parquet")
    days = np.unique(feature.index.date)

    def last_day_before(cutoff):
        return days[days < cutoff][-1]

    data = feature.reset_index().merge(target.reset_index(), on=["ts", "ticker"])
    dates = data["ts"].dt.date
    train = data[(dates >= TRAIN_START) & (dates < last_day_before(TEST_START))].sort_values("ts", ignore_index=True)
    del feature, target, data, dates
    train_date = train["ts"].dt.date

    ols = sm.OLS(train["ret"], train[FEATURES].astype(np.float64))
    plain = ols.fit()
    clustered = ols.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(train_date)[0]})

    cross = train.groupby("ts")[FEATURES + ["ret"]].apply(lambda g: sm.OLS(g["ret"], g[FEATURES]).fit().params)
    daily = cross.groupby(cross.index.date).mean()
    fama_macbeth = [sm.OLS(daily[name], np.ones(len(daily))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                    for name in FEATURES]
    result = pd.DataFrame({"coefficient": plain.params, "t OLS": plain.tvalues, "t clustered by day": clustered.tvalues,
                           "Fama-MacBeth coefficient": [r.params.iloc[0] for r in fama_macbeth],
                           "t Fama-MacBeth": [r.tvalues.iloc[0] for r in fama_macbeth]})

    validation = []
    for year in VALIDATION_YEARS:
        fit_rows = train_date < last_day_before(date(year, 1, 1))
        beta = sm.OLS(train.loc[fit_rows, "ret"], train.loc[fit_rows, FEATURES].astype(np.float64)).fit().params
        rows = train[(train_date >= date(year, 1, 1)) & (train_date < date(year + 1, 1, 1))]
        ic = rows.assign(forecast=rows[FEATURES] @ beta).groupby("ts")[["forecast", "ret"]].apply(
            lambda g: g["forecast"].corr(g["ret"]))
        validation.append(ic.groupby(ic.index.date).mean())
    validation = pd.concat(validation)

    print(f"fit on {train['ts'].min().date()}..{train['ts'].max().date()}, {len(train):,} rows, {len(daily)} days")
    print(result.to_string())
    print(f"walk-forward validation IC {validation.mean():.4f}")
    print("PARAMS =", {name: float(value) for name, value in plain.params.items()})
    return result, validation


if __name__ == "__main__":
    fit()
