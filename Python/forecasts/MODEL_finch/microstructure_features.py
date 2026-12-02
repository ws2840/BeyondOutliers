"""Research scores from the last available Nasdaq print, executable quotes and sector peers."""
from functools import lru_cache

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from forecasts.feature_gen_api import DATA_DIR as DATA
from market_data.universe import get_universe

TZ = "US/Eastern"
FIRST, LAST = "2019-05-02", "2025-12-31"
SCORES = ["print_fade", "recent_mid", "multiday_mid"]


@lru_cache(maxsize=80)
def sectors_for_month(month_end):
    loading = pd.read_parquet(DATA / "beta_loading" / f"{month_end.date()}.parquet")
    sectors = loading.set_index("ticker").filter(regex="^gics_")
    return sectors.idxmax(axis=1).where(sectors.sum(axis=1) == 1)


def quote_day(day):
    """Only use exact minute-end snapshots, positive displayed size and contemporaneous bars."""
    path = DATA / "spread" / f"{day.date()}.parquet"
    fields = ["symbol", "price", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00",
              "bid_ct_00", "ask_ct_00"]
    quotes = pd.read_parquet(path, columns=fields).rename(columns={"symbol": "ticker"})
    prices = quotes[["bid_px_00", "ask_px_00", "price"]].mask(lambda p: p == np.iinfo(np.int64).max)
    bid, ask, last = (prices[name].astype(float) / 1e9 for name in prices)
    positive_size = quotes["bid_sz_00"].gt(0) & quotes["ask_sz_00"].gt(0)
    valid = (bid > 0) & (ask > bid) & positive_size
    quotes["mid"] = ((bid + ask) / 2).where(valid)
    quotes["half"] = ((ask - bid) / 2).where(valid)
    quotes["last"] = last.where((last >= bid) & (last <= ask))
    quotes = quotes.loc[quotes["ticker"].isin(get_universe(day))]
    keys = ["ts", "ticker"]
    quotes = quotes.reset_index().set_index(keys).dropna(subset=["mid"])

    bars = pd.read_parquet(DATA / "XNAS.ITCH" / str(day.date()) / "all.parquet",
                           columns=["ticker", "close", "adjust_factor", "split_factor"])
    observed = quotes.join(bars.set_index("ticker", append=True), how="left")
    # A price may be stale even when the supplied last print and bar close agree.
    same_print = np.isclose(observed["last"], observed["close"], rtol=0, atol=0.5e-9)
    observed["print_fade"] = ((observed["mid"] - observed["last"]) / observed["half"]).where(same_print)
    observed["half_frac"] = observed["half"] / observed["mid"]
    observed["adjusted_mid"] = observed["mid"] * observed["adjust_factor"].where(observed["adjust_factor"] > 0)
    observed["split_mid"] = observed["mid"] * observed["split_factor"].where(observed["split_factor"] > 0)
    split = observed["split_factor"].where(observed["split_factor"] > 0)
    observed["bid_depth"] = observed["bid_sz_00"] / split
    observed["ask_depth"] = observed["ask_sz_00"] / split
    bid_size, ask_size = observed["bid_sz_00"].astype(float), observed["ask_sz_00"].astype(float)
    observed["size_pressure_raw"] = (bid_size - ask_size) / (bid_size + ask_size)
    bid_count, ask_count = observed["bid_ct_00"].astype(float), observed["ask_ct_00"].astype(float)
    count = (bid_count + ask_count).where((bid_count > 0) & (ask_count > 0))
    observed["count_pressure"] = (bid_count - ask_count) / count
    prior_month = day - pd.offsets.MonthEnd(1)
    observed["sector"] = observed.index.get_level_values("ticker").map(sectors_for_month(prior_month))
    return observed[["print_fade", "half_frac", "adjusted_mid", "split_mid", "sector",
                     "bid_depth", "ask_depth", "count_pressure", "size_pressure_raw"]]


def sector_deviation(changes, sector):
    """Compare the move with sector peers observed at the same hour."""
    peers = changes.groupby([changes.index.get_level_values("ts"), sector], observed=True)
    return (changes - peers.transform("median")).where(peers.transform("count") >= 5)


def build_points(include_diagnostics=True):
    sessions = mcal.get_calendar("XNYS").schedule(FIRST, LAST).index
    ticks = pd.concat([quote_day(day) for day in sessions]).sort_index()
    ticks["sector"] = ticks["sector"].astype("category")
    times = sessions.repeat(6) + pd.to_timedelta(np.tile(range(10, 16), len(sessions)), unit="h")
    clock = times.tz_localize(TZ).rename("ts")
    log_mid = np.log(ticks["adjusted_mid"].unstack("ticker").reindex(clock))

    two_moves = log_mid.diff(2).where(log_mid.shift(1).notna()).stack().reindex(ticks.index)
    ticks["recent_mid"] = -sector_deviation(two_moves, ticks["sector"])
    deviations = []
    for lag in range(1, 6):
        same_hour_move = log_mid.diff(6 * lag).stack().reindex(ticks.index)
        deviations.append(sector_deviation(same_hour_move, ticks["sector"]))
    ticks["multiday_mid"] = -pd.concat(deviations, axis=1).median(axis=1, skipna=False)

    # Freeze the cross section before joining targets or checking future quote coverage.
    for name in SCORES:
        ticks[f"{name}_raw"] = ticks[name]
        ticks[name] = ticks[name].groupby(level="ts").rank(pct=True) - 0.5

    if not include_diagnostics:
        return ticks.drop(columns="adjusted_mid").reset_index()

    # Independent valuation diagnostic, never a model input. Only consecutive
    # scheduled days with a mid at both exact clock hours can contribute.
    next_mid_return = np.expm1(log_mid.shift(-6) - log_mid).stack().reindex(ticks.index)
    ticks["next_mid_return"] = next_mid_return
    ticks["next_mid_sector_resid"] = sector_deviation(next_mid_return, ticks["sector"])
    return ticks.drop(columns="adjusted_mid").reset_index()
