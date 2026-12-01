"""
Finch fit on the train period 2019-05-02 <= t < 2025-01-01 (features start in 2020; 2025 is the test period).

The combination is fixed in advance, not fitted: the forecast is the equal-weight mean of the five z-scored members
of finch_feature_gen.py. The choice was made on 2020-2022 (combination_protocol.md) and checked on 2023-2024; an
IC-weighted variant shrunk 50% to equal did no better. One pooled no-intercept OLS of the 1-day forward residual
return (data/target/1h_bar.parquet) on the composite puts it in return units: forecast = scale * mean_k z_k.

fit() reports member and composite IC on the published targets by decision date.
The member models are refit annually. Scale estimates use only labels fully
realized by the start of the forecast year. The 2020 composite has no prior
feature year to estimate a scale; its sign and equal weights were specified in advance.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.feature_gen_api import DATA_DIR
from forecasts.MODEL_finch.finch_feature_gen import FEATURES, load_features
from forecasts.MODEL_finch.validation_targets import published_target_end_dates

TRAIN_START = pd.Timestamp("2019-05-02", tz="US/Eastern")
TEST_START = pd.Timestamp("2025-01-01", tz="US/Eastern")
VALIDATION_YEARS = range(2020, 2025)
NW_LAGS = 5
RAVEN_BETA = -0.00016437284522167255  # chihuahuan_raven_forecast_gen.PARAMS["res_1h_ema4h"]


def nw_t(x, lags=NW_LAGS):
    """Newey-West t-stat of the mean of a daily series."""
    e = pd.Series(x).dropna().to_numpy(float)
    d, n = e - e.mean(), len(e)
    lrv = d @ d / n + 2 * sum((1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n for k in range(1, lags + 1))
    return e.mean() / np.sqrt(lrv / n)


def daily_ic(data, col, target="ret", rank=False):
    """Cross-sectional correlation at each decision time, averaged by day."""
    x, y = data[col], data[target]
    if rank:
        x, y = x.groupby(data["ts"]).rank(), y.groupby(data["ts"]).rank()
    g = pd.DataFrame({"ts": data["ts"], "x": x - x.groupby(data["ts"]).transform("mean"),
                      "y": y - y.groupby(data["ts"]).transform("mean")})
    s = (g.assign(xy=g.x * g.y, xx=g.x ** 2, yy=g.y ** 2).groupby("ts")[["xy", "xx", "yy"]].sum())
    ic = s.xy / np.sqrt(s.xx * s.yy)
    return ic.groupby(ic.index.tz_localize(None).normalize()).mean()


def _development_sample(end):
    """Keep the published evaluation universe and record when its labels became observable."""
    bounds = [("ts", ">=", TRAIN_START), ("ts", "<", end)]
    target = pd.read_parquet(DATA_DIR / "target" / "1h_bar.parquet", filters=bounds)
    raven = pd.read_parquet(DATA_DIR / "forecasts/chihuahuan_raven/feature1.parquet",
                            columns=["ticker", "res_1h_ema4h"], filters=bounds)
    keys = ["ts", "ticker"]
    data = load_features(filters=bounds).reset_index().merge(target.reset_index(), on=keys)
    data = data.merge(raven.reset_index(), on=keys, how="left")
    data = data.merge(published_target_end_dates(end), on=keys, validate="one_to_one")
    data["composite"] = data[FEATURES].mean(axis=1)
    data["raven"] = RAVEN_BETA * data["res_1h_ema4h"]
    return data


def load_train(end=TEST_START):
    """Features and published outcomes that were fully observable before the given day."""
    end = pd.Timestamp(end)
    end = end.tz_localize(TRAIN_START.tz) if end.tz is None else end.tz_convert(TRAIN_START.tz)
    end = end.normalize()
    data = _development_sample(end)
    return data.loc[data.label_end_date < end.tz_localize(None)]


def scale_from(data):
    """No-intercept OLS slope of the target on the composite."""
    x, y = data["composite"].to_numpy(float), data["ret"].to_numpy(float)
    return float(x @ y / (x @ x))


def fit():
    data = _development_sample(TEST_START)
    members = {}
    with_raven = data.dropna(subset=["res_1h_ema4h"])
    for name in FEATURES:
        ic = daily_ic(data, name, rank=True)
        members[name] = {"rank IC": ic.mean(), "t": nw_t(ic), "years > 0": int((ic.groupby(ic.index.year).mean() > 0).sum()),
                         "corr with raven": with_raven.groupby("ts")[[name, "raven"]]
                         .apply(lambda g: g[name].corr(g["raven"])).mean()}
    feature_table = pd.DataFrame(members).T
    rows = {}
    for metric, rank in [("IC", False), ("rank IC", True)]:
        finch = daily_ic(data, "composite", rank=rank)
        raven = daily_ic(data.dropna(subset=["raven"]), "raven", rank=rank)
        both = pd.concat({"finch": finch, "raven": raven, "finch - raven": finch - raven}, axis=1).dropna()
        for model in both:
            s = both[model]
            by_year = s.groupby(s.index.year).mean()
            rows[(metric, model)] = {**{str(y): by_year.get(y, np.nan) for y in VALIDATION_YEARS},
                                     "mean": s.mean(), "t": nw_t(s)}
    validation = pd.DataFrame(rows).T
    validation.index.names = ["metric", "model"]
    # Accuracy tables above evaluate all published outcomes for each decision year.
    # Fitting a scale instead requires the entire price window to have finished.
    scales = {str(y): scale_from(data.loc[data.label_end_date < pd.Timestamp(y, 1, 1)])
              for y in VALIDATION_YEARS[1:]}
    validation.attrs["walk_forward_scale"] = scales
    validation.attrs["corr"] = float(data.dropna(subset=["raven"]).groupby("ts")[["composite", "raven"]]
                                     .apply(lambda g: g.composite.corr(g.raven, method="spearman")).mean())
    train = data.loc[data.label_end_date < TEST_START.tz_localize(None)]
    params = {"features": FEATURES, "scale": scale_from(train)}
    print(feature_table.round(4))
    print(validation.round(4))
    print("walk-forward scale (bps per unit):", {k: round(1e4 * v, 3) for k, v in scales.items()})
    print("PARAMS =", params)
    return feature_table, validation, params


if __name__ == "__main__":
    fit()
