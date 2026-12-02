"""
Selkirk fit on the train period 2019-05-02 <= t < 2025-01-01 (2025 is the test period, not used here).

Combination: an IC-weighted composite of the features of selkirk_feature_gen.py,
    s_{i,t} = sum_k w_k z_{k,i,t},   w_k = mean train rank IC of feature k (features with a negative train IC get 0),
then one pooled no-intercept OLS of the 1-day forward residual return on s puts the forecast in return units:
    forecast_{i,t} = scale * s_{i,t}.
A pooled OLS on all features at once was tried first; the fat-tailed target makes its coefficients unstable (some
change sign between years) and its walk-forward IC was below 0.002, so the weights come from rank ICs instead.

Walk-forward validation: each year 2020..2024 is predicted with weights and scale from earlier train years only.
Also reported: each feature's train IC and its correlation with Chihuahuan Raven's feature, and the walk-forward IC
(Pearson and rank) of Raven alone vs Raven + Selkirk (joint no-intercept OLS on both), to show what Selkirk adds.
Scaling the composite by each stock's residual volatility (IC x sigma x z) was tried and dropped: its coefficient
changed sign across years and it lowered the ensemble IC, since the composite leans toward low-volatility stocks.
A target on day d ends at the same time on the next trading day, so the targets of a fit stop before the last trading
day before its cutoff. The weights and scale are copied into PARAMS in selkirk_forecast_gen.py.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR
from forecasts.MODEL_selkirk.selkirk_feature_gen import FEATURES, load_features

TRAIN_START = date(2019, 5, 2)
TEST_START = date(2025, 1, 1)
VALIDATION_YEARS = range(2020, 2025)
NW_LAGS = 5


def nw_t(x, lags=NW_LAGS):
    """Newey-West t-stat of the mean of a daily series."""
    x = np.asarray(pd.Series(x).dropna(), float)
    e, n = x - x.mean(), len(x)
    lrv = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return x.mean() / np.sqrt(lrv / n)


def _corr_by_ts(ts, x, y):
    """Pearson correlation of x and y within each ts (vectorized; rows with a NaN are dropped)."""
    d = pd.DataFrame({"ts": ts, "x": x, "y": y}).dropna()
    d["xx"], d["yy"], d["xy"], d["n"] = d["x"] ** 2, d["y"] ** 2, d["x"] * d["y"], 1.0
    s = d.groupby("ts")[["x", "y", "xx", "yy", "xy", "n"]].sum()
    cov = s["xy"] - s["x"] * s["y"] / s["n"]
    return cov / np.sqrt((s["xx"] - s["x"] ** 2 / s["n"]) * (s["yy"] - s["y"] ** 2 / s["n"]))


def rank_ic(data, columns, target="ret"):
    """Spearman IC of each column with the target at each decision time (DataFrame indexed by ts)."""
    ranks = data.groupby("ts")[[*columns, target]].rank()
    return pd.DataFrame({c: _corr_by_ts(data["ts"].to_numpy(), ranks[c].to_numpy(), ranks[target].to_numpy())
                         for c in columns})


def pearson_by_ts(data, a, b):
    return _corr_by_ts(data["ts"].to_numpy(), data[a].to_numpy(), data[b].to_numpy())


def load_train():
    feature = load_features()
    raven = pd.read_parquet(DATA_DIR / "forecasts" / "chihuahuan_raven" / "feature1.parquet")
    target = pd.read_parquet(DATA_DIR / "target" / "1h_bar.parquet")
    days = np.unique(feature.index.date)
    last_train_day = days[days < TEST_START][-1]
    data = (feature.reset_index().merge(raven.reset_index(), on=["ts", "ticker"])
            .merge(target.reset_index(), on=["ts", "ticker"]))
    d = data["ts"].dt.date
    data = data[(d >= TRAIN_START) & (d < last_train_day)].sort_values("ts", ignore_index=True)
    data[FEATURES] = data[FEATURES].astype("float64")
    return data, days


def weights_from(ic):
    w = ic.mean().clip(lower=0)
    return w / w.sum()


def scale_from(data, w):
    s = data[FEATURES].to_numpy() @ w.to_numpy()
    return float(s @ data["ret"].to_numpy() / (s @ s))


def fit():
    """Returns (feature table, walk-forward validation table, PARAMS)."""
    data, days = load_train()
    year = data["ts"].dt.year.to_numpy()
    ts_year = data.groupby("ts")["ts"].first().dt.year

    ic = rank_ic(data, FEATURES + ["res_1h_ema4h"])
    daily_ic = ic.groupby(ic.index.date).mean()
    corr_raven = {c: pearson_by_ts(data, c, "res_1h_ema4h").mean() for c in FEATURES}
    features = pd.DataFrame({"train rank IC": daily_ic[FEATURES].mean(),
                             "t": [nw_t(daily_ic[c]) for c in FEATURES],
                             "years with IC > 0": [(ic[c].groupby(ts_year).mean() > 0).sum() for c in FEATURES],
                             "corr with Raven feature": pd.Series(corr_raven)})

    val = []
    models = ["selkirk", "raven", "raven + selkirk"]
    for y in VALIDATION_YEARS:
        cutoff = days[days < date(y, 1, 1)][-1]
        past = (year < y) & (data["ts"].dt.date < cutoff).to_numpy()
        w = weights_from(ic[ts_year.reindex(ic.index).to_numpy() < y][FEATURES])
        data["composite"] = data[FEATURES].to_numpy() @ w.to_numpy()
        scale = scale_from(data[past], w)

        def ols(cols):
            return np.linalg.lstsq(data.loc[past, cols].to_numpy(), data.loc[past, "ret"].to_numpy(), rcond=None)[0]
        raven_beta, joint = ols(["res_1h_ema4h"]), ols(["res_1h_ema4h", "composite"])
        rows_y = data[year == y].copy()
        rows_y["selkirk"] = scale * rows_y["composite"]
        rows_y["raven"] = raven_beta[0] * rows_y["res_1h_ema4h"]
        rows_y["raven + selkirk"] = rows_y[["res_1h_ema4h", "composite"]].to_numpy() @ joint  # joint OLS weights
        ranks = rows_y.groupby("ts")[[*models, "ret"]].rank()
        ranks["ts"] = rows_y["ts"].to_numpy()
        val.append(pd.DataFrame({**{f"IC {m}": pearson_by_ts(rows_y, m, "ret") for m in models},
                                 **{f"rank IC {m}": pearson_by_ts(ranks, m, "ret") for m in models},
                                 "corr": pearson_by_ts(rows_y, "selkirk", "raven")}))
    val = pd.concat(val)
    val_daily = val.groupby(val.index.date).mean()
    rows = {}
    for kind in ["IC", "rank IC"]:
        for m in models:
            s = val_daily[f"{kind} {m}"]
            rows[(kind, m)] = [s.mean(), nw_t(s), val[f"{kind} {m}"].groupby(val.index.year).mean().min()]
        gain = val_daily[f"{kind} raven + selkirk"] - val_daily[f"{kind} raven"]
        rows[(kind, "gain over raven")] = [gain.mean(), nw_t(gain), np.nan]
    validation = pd.DataFrame(rows, index=["mean", "t", "min year"]).T
    validation.index.names = ["metric", "model"]
    validation.attrs["corr"] = val_daily["corr"].mean()

    w = weights_from(ic[FEATURES])
    params = {"weights": {k: float(v) for k, v in w.items()}, "scale": scale_from(data, w)}
    composite = data[FEATURES].to_numpy() @ w.to_numpy()
    joint = np.linalg.lstsq(np.column_stack([data["res_1h_ema4h"].to_numpy(), composite]), data["ret"].to_numpy(),
                            rcond=None)[0]
    validation.attrs["joint"] = {"raven feature": float(joint[0]), "selkirk composite": float(joint[1])}
    validation.attrs["raven_beta"] = float(data["res_1h_ema4h"] @ data["ret"] / (data["res_1h_ema4h"] @ data["res_1h_ema4h"]))
    print(f"fit on {data['ts'].min().date()}..{data['ts'].max().date()}, {len(data):,} rows")
    print(features.round(4).to_string())
    print(validation.round(4).to_string(), f"\ncorr(selkirk, raven forecasts) {validation.attrs['corr']:.3f}")
    print("PARAMS =", params)
    return features, validation, params


if __name__ == "__main__":
    fit()
