"""Annual walk-forward Ridge readouts of fixed 7-bar and 35-bar path encodings."""
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from .path_features import DATA, TZ
from ..validation_targets import load_validation_targets
from ..five_signal_metrics import daily_ic

NAMES = ["path7", "path35", "raven"]


def sufficient_stats(frame, columns):
    """Weighted moments yield exactly the standardized train-only Ridge solution."""
    n = len(columns)
    moments = np.zeros((n+2, n+2))
    for lo in range(0, len(frame), 75_000):
        f = frame.iloc[lo:lo + 75_000]
        x = np.column_stack([f[columns].to_numpy(dtype=float), np.ones(len(f)), f.target_z])
        moments += x.T @ (x * f.weight.to_numpy()[:, None])
    xx = frame.raven_feature.to_numpy()
    return moments, np.array([xx @ frame.ret.to_numpy(), xx @ xx])


def fit(history, keep):
    n = history[-2, -2]
    mean = history[keep, -2] / n
    ymean = history[-2, -1] / n
    cov = history[np.ix_(keep, keep)] / n - np.outer(mean, mean)
    scale = np.sqrt(np.maximum(np.diag(cov), 0))
    scale[scale < 1e-7] = 1
    xy = (history[keep, -1] / n - mean * ymean) / scale
    normalized = cov / np.outer(scale, scale)
    slopes = np.linalg.solve(normalized + 0.05 * np.eye(len(keep)), xy) / scale
    return slopes, ymean - slopes @ mean


def run(cache):
    start, end = (pd.Timestamp(d, tz=TZ) for d in ["2019-05-02", "2026-01-01"])
    keys = ["ts", "ticker"]
    raven = pd.read_parquet(DATA / "forecasts/chihuahuan_raven/feature1.parquet",
                            columns=["ticker", "res_1h_ema4h"], filters=[("ts", ">=", start), ("ts", "<", end)])
    raven = raven.rename(columns={"res_1h_ema4h": "raven_feature"}).reset_index()
    target = load_validation_targets().merge(raven, on=keys, validate="one_to_one")
    feature_path = cache / "features.parquet"
    columns = [c for c in pq.read_schema(feature_path).names if c not in keys]
    dims = (len(columns)+2, len(columns)+2)
    stats = defaultdict(lambda: np.zeros(dims))
    raven_stats = defaultdict(lambda: np.zeros(2))
    daily = []
    for year in range(2019, 2026):
        t0 = pd.Timestamp(year, 1, 1, tz=TZ)
        t1 = pd.Timestamp(year+1, 1, 1, tz=TZ)
        live = pd.read_parquet(feature_path, filters=[("ts", ">=", t0), ("ts", "<", t1)])
        valid = target.loc[target.ts.dt.year == year]
        frame = valid.merge(live, on=keys, validate="one_to_one")
        group = frame.groupby("ts").ret
        frame["weight"] = 1 / group.transform("size")
        frame["target_z"] = ((frame.ret - group.transform("mean")) / group.transform("std")).clip(-3, 3)

        if year >= 2020:
            train = sum(v for date, v in stats.items() if date < year)
            xy, xx = sum(v for date, v in raven_stats.items() if date < year)
            pred = live[keys].copy()
            for length in [7, 35]:
                names = [c for c in columns if c.startswith(("last_", f"h{length}_"))]
                keep = [columns.index(name) for name in names]
                beta, intercept = fit(train, keep)
                pred[f"path{length}"] = live[names].to_numpy() @ beta + intercept
            pred.to_parquet(cache / f"live_{year}.parquet", compression="zstd", index=False)
            scores = frame[keys + ["ret"]].assign(raven=(xy / xx) * frame.raven_feature)
            scores = scores.merge(pred, on=keys, validate="one_to_one")
            scores.to_parquet(cache / f"oof_{year}.parquet", compression="zstd", index=False)
            daily.append(daily_ic(scores, NAMES))
        # Labels crossing New Year are assigned to their realization year.
        for realized, rows in frame.groupby(frame.end_date.dt.year):
            moment, rav = sufficient_stats(rows, columns)
            stats[realized] += moment
            raven_stats[realized] += rav
        print(f"{year}: {len(frame):,} usable stock-hours", flush=True)

    daily = pd.concat(daily)
    years = pd.DatetimeIndex(daily.index).year
    selected = daily.loc[years <= 2022, ["path7", "path35"]].mean().idxmax()
    daily["selected_minus_raven"] = daily[selected] - daily.raven
    daily["long_minus_short"] = daily.path35 - daily.path7
    daily.to_parquet(cache / "daily_ic.parquet")
    rows = []
    for period, f in [("all", daily), ("discovery", daily.loc[years <= 2022]),
                      ("confirmation", daily.loc[years >= 2023]), *daily.groupby(years)]:
        for model in NAMES + ["selected_minus_raven", "long_minus_short"]:
            ic = f[model]
            test = sm.OLS(ic, np.ones(len(ic))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            rows.append([period, selected, model, len(ic), int(f.stock_hours.sum()), ic.mean(), test.tvalues.iloc[0]])
    summary = pd.DataFrame(rows, columns=["period","selected","model","days","stock_hours","ic","nw_t"])
    summary.to_csv(cache / "summary.csv", index=False)
    print(summary.loc[summary.period.isin(["all","discovery","confirmation"])].to_string(index=False))
