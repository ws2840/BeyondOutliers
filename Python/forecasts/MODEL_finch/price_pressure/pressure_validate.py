"""Validate three predeclared pressure models; choose a calibration on 2020–22 only."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge

from .pressure_features import DATA, FAMILY, TZ
from ..validation_targets import load_validation_targets
from ..five_signal_metrics import daily_ic

NAMES = ["residual6", "pooled", "by_clock", "raven"]
RAVEN = "res_1h_ema4h"


def fit_ridge(train):
    """Each timestamp contributes one unit of loss, independent of stock count."""
    weights = 1.0 / train.groupby("ts")["ret"].transform("size")
    model = Ridge(alpha=0.02 * weights.sum(), solver="cholesky")
    model.fit(train[FAMILY], train.target_z, sample_weight=weights)
    return model


def groups(ts):
    return np.select([ts.dt.hour == 10, ts.dt.hour <= 13], [0, 1], default=2)


def validate(cache):
    features = pd.read_parquet(cache / "features.parquet")
    t0 = pd.Timestamp("2019-05-02", tz=TZ)
    end = pd.Timestamp("2026-01-01", tz=TZ)
    raven = pd.read_parquet(DATA / "forecasts/chihuahuan_raven/feature1.parquet",
                            columns=["ticker", RAVEN], filters=[("ts", ">=", t0), ("ts", "<", end)])
    sample = load_validation_targets().merge(raven.reset_index(), on=["ts", "ticker"], validate="one_to_one")
    sample = sample.merge(features, on=["ts", "ticker"], validate="one_to_one")
    y = sample.groupby("ts").ret
    sample["target_z"] = ((sample.ret - y.transform("mean")) / y.transform("std")).clip(-3, 3)
    sample["clock_group"] = groups(sample.ts)
    folds, trading = [], []
    for year in range(2020, 2026):
        train = sample.loc[sample.end_date < pd.Timestamp(year, 1, 1)]
        test = sample.loc[sample.ts.dt.year == year]
        # Predict also on stocks without future labels. The execution diagnostic
        # uses the trade-time rows, not the intersection used to evaluate IC.
        live = features.loc[features.ts.dt.year == year].copy()
        live["residual6"] = live.res6
        live["pooled"] = fit_ridge(train).predict(live[FAMILY])
        live["clock_group"] = groups(live.ts)
        for group, portion in train.groupby("clock_group"):
            keep = live.clock_group == group
            live.loc[keep, "by_clock"] = fit_ridge(portion).predict(live.loc[keep, FAMILY])
        live = live[["ts", "ticker", *NAMES[:-1]]]
        live.to_parquet(cache / f"live_{year}.parquet", compression="zstd", index=False)
        x = train[RAVEN].to_numpy()
        slope = (x @ train.ret.to_numpy()) / (x @ x)
        preds = test[["ts", "ticker", "ret"]].assign(raven=test[RAVEN] * slope)
        folds.append(preds.merge(live, on=["ts", "ticker"], validate="one_to_one"))
        trading.append(live.loc[live.ts.dt.hour == 10])
    oof = pd.concat(folds, ignore_index=True)
    daily = daily_ic(oof, NAMES)
    discovery = pd.DatetimeIndex(daily.index).year <= 2022
    selected = daily.loc[discovery, ["pooled", "by_clock"]].mean().idxmax()
    oof["score"] = oof[selected]
    oof.to_parquet(cache / "oof.parquet", compression="zstd", index=False)
    trade = pd.concat(trading, ignore_index=True)
    trade["score"] = trade[selected]
    trade.to_parquet(cache / "trading.parquet", compression="zstd", index=False)
    daily["selected_minus_raven"] = daily[selected] - daily.raven
    daily["selected_minus_residual6"] = daily[selected] - daily.residual6
    daily.to_parquet(cache / "daily_ic.parquet")
    rows = []
    for period, f in [("all", daily), ("discovery", daily.loc[discovery]),
                      ("confirmation", daily.loc[~discovery]), *daily.groupby(pd.DatetimeIndex(daily.index).year)]:
        for name in [*NAMES, "selected_minus_raven", "selected_minus_residual6"]:
            ic = f[name]
            nw = sm.OLS(ic, np.ones(len(ic))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            rows.append([period, selected, name, len(ic), int(f.stock_hours.sum()), ic.mean(), nw.tvalues.iloc[0]])
    stats = pd.DataFrame(rows, columns=["period", "selected", "model", "days", "stock_hours", "ic", "nw_t"])
    stats.to_csv(cache / "summary.csv", index=False)
    return stats
