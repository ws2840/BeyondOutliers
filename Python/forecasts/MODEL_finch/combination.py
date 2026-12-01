"""Align the five Finch signals on the decision-time universe and put them on one scale."""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from forecasts.feature_gen_api import DATA_DIR
from market_data.universe import get_universe

FEATURES = ["mid_anchor", "rank_pressure", "path", "book", "quality"]
KEYS = ["ts", "ticker"]
TIMEZONE = "US/Eastern"


def live_grid(year):
    """Include an eligible stock if it has a completed, positive-price bar."""
    sessions = mcal.get_calendar("XNYS").schedule(f"{year}-01-01", f"{year}-12-31")
    frames = []
    for day, close in sessions.market_close.items():
        path = DATA_DIR / "XNAS.ITCH" / str(day.date()) / "all.parquet"
        bars = pd.read_parquet(path, columns=["ticker", "close"])
        eligible = bars.ticker.isin(get_universe(day)) & bars.close.gt(0)
        decision = (bars.index.hour >= 10) & (bars.index.hour <= 15) & (bars.index < close)
        frames.append(bars.loc[eligible & decision, ["ticker"]].reset_index())
    return pd.concat(frames, ignore_index=True)


def components(year, cache):
    """Join the member scores before looking at any stock's future return."""
    frame = live_grid(year)
    bounds = [
        ("ts", ">=", pd.Timestamp(year, 1, 1, tz=TIMEZONE)),
        ("ts", "<", pd.Timestamp(year + 1, 1, 1, tz=TIMEZONE)),
    ]
    hourly_files = [
        ("microstructure/points-and-depth.parquet", "multiday_mid", "mid_anchor"),
        (f"price_pressure/live_{year}.parquet", "pooled", "rank_pressure"),
        (f"price_path/live_{year}.parquet", "path35", "path"),
        ("microstructure/orderbook.parquet", "persistent_pressure", "book"),
    ]
    for filename, column, name in hourly_files:
        member = pd.read_parquet(cache / filename, columns=[*KEYS, column], filters=bounds)
        frame = frame.merge(member.rename(columns={column: name}), on=KEYS,
                            how="left", validate="one_to_one")

    frame["month"] = frame.ts.dt.tz_localize(None).dt.to_period("M")
    monthly = pd.read_parquet(cache / "fundamental/live_monthly.parquet",
                              columns=["ticker", "month", "quality"])
    frame = frame.merge(monthly, on=["ticker", "month"], how="left", validate="many_to_one")

    # Use the available cross-section for each member. A missing or constant
    # member contributes a neutral zero to the fixed five-way average.
    raw = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    by_hour = raw.groupby(frame.ts)
    sd = by_hour.transform("std", ddof=0).replace(0, np.nan)
    scores = (raw - by_hour.transform("mean")) / sd
    frame[FEATURES] = scores.clip(-3, 3).fillna(0).astype("float32")
    return frame[[*KEYS, *FEATURES]]
