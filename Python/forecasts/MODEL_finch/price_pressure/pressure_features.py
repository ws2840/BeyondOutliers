"""Price pressure measured from past residuals, sector prices and a bar-based VWAP proxy."""

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from scipy.special import ndtri

from forecasts.feature_gen_api import DATA_DIR as DATA
from market_data.universe import get_universe

FAMILY = ["res1", "res3", "res6", "res14", "sector6", "sector14", "vwap3", "vwap7", "vwap14"]
TZ = "US/Eastern"


def read_bars(schedule):
    parts = []
    for day, row in schedule.iterrows():
        cols = ["ticker", "high", "low", "close", "volume", "adjust_factor", "split_factor"]
        path = DATA / "XNAS.ITCH" / str(day.date()) / "all.parquet"
        bars = pd.read_parquet(path, columns=cols)
        keep = (bars.index.hour >= 10) & (bars.index.hour <= 16)
        keep &= (bars.index <= row.market_close) & bars.ticker.isin(get_universe(day))
        bars = bars.loc[keep]
        adj = bars.adjust_factor.where(bars.adjust_factor > 0)
        price = bars.close * adj
        typical = (bars.high + bars.low + bars.close) / 3 * adj
        shares = bars.volume / bars.split_factor.where(bars.split_factor > 0)
        parts.append(pd.DataFrame({"ticker": bars.ticker, "price": price, "shares": shares,
                                   "notional": typical * shares}, index=bars.index))
    return pd.concat(parts)


def build_features(end="2025-12-31"):
    schedule = mcal.get_calendar("XNYS").schedule("2018-07-01", end)
    bars = read_bars(schedule)
    px = bars.pivot(columns="ticker", values="price")
    volume = bars.pivot(columns="ticker", values="shares")
    notional = bars.pivot(columns="ticker", values="notional")
    lag = pd.read_parquet(DATA / "res_lag_returns/1h_bar.parquet", columns=["ticker", "ret"],
                          filters=[("ts", ">=", px.index[0]), ("ts", "<=", px.index[-1])])
    lag = lag.pivot(columns="ticker", values="ret").reindex_like(px)
    # The shared raw return generator can retain afternoon trades on shortened days.
    # Do not use the following opening return as a conventional close-to-open move.
    short = schedule.market_close.dt.tz_convert(TZ).dt.hour.lt(16)
    after_short = schedule.index[short.shift(1, fill_value=False)].tz_localize(TZ)
    lag.loc[lag.index.isin(after_short + pd.Timedelta(hours=10))] = np.nan
    sig = lag.shift(1).rolling(140, min_periods=100).std().where(lambda x: x > 0)
    decision = px.index[px.index.hour < 16]
    columns = {}
    for h in [1, 3, 6, 14]:
        columns[f"res{h}"] = (-lag.rolling(h).sum() / (sig * np.sqrt(h))).loc[decision]
    for h in [3, 7, 14]:
        proxy = notional.rolling(h).sum() / volume.rolling(h).sum().replace(0, np.nan)
        columns[f"vwap{h}"] = (-np.log(px / proxy) / (sig * np.sqrt(h))).loc[decision]

    # Sector comes from a month-end known before the decision month.
    previous_month = decision.tz_localize(None).to_period("M") - 1
    for h in [6, 14]:
        returns = np.log(px / px.shift(h)).loc[decision]
        pieces = []
        for month in previous_month.unique():
            source = DATA / "beta" / f"{month.end_time.date()}.parquet"
            sector = pd.read_parquet(source, columns=["ticker", "gsector"]).set_index("ticker").gsector
            rows = returns.loc[previous_month == month]
            midpoint = rows.T.groupby(sector, observed=True).transform("median").T
            pieces.append(-(rows - midpoint) / (sig.loc[rows.index] * np.sqrt(h)))
        columns[f"sector{h}"] = pd.concat(pieces)

    # Rank on contemporaneously observable stocks before any future-target join.
    common = np.logical_and.reduce([x.notna().to_numpy() for x in columns.values()])
    signals = []
    for name in FAMILY:
        value = columns[name].where(common)
        ranks = value.rank(axis=1)
        percent = ranks.subtract(0.5).div(value.count(axis=1), axis=0)
        z = ndtri(percent.clip(0.005, 0.995)).astype("float32")
        signals.append(z.stack().dropna().rename(name))
    return pd.concat(signals, axis=1).reset_index()
