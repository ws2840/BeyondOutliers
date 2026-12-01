"""Label availability for Finch's member fits and its published-target calibration."""
from functools import lru_cache

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from forecasts.feature_gen_api import DATA_DIR as DATA
from market_data.universe import get_universe

TIMEZONE = "US/Eastern"
START = pd.Timestamp("2019-05-02", tz=TIMEZONE)
HOLDOUT = pd.Timestamp("2026-01-01", tz=TIMEZONE)


@lru_cache(maxsize=1)
def published_target_end_dates(end):
    """Trading date when each published target's seven *observed* residuals were available.

    The cutoff is exclusive. Labels still unfinished at that cutoff receive its date.
    Each next opening price occurs on the date of the next eligible raw bar, which
    can differ from the next exchange date for a thinly traded stock.
    """
    cutoff = end.tz_localize(None)
    sessions = mcal.get_calendar("XNYS").valid_days(START.date(), (end - pd.Timedelta(days=1)).date())
    raw_days = []
    for day in sessions.tz_localize(None):
        path = DATA / "XNAS.ITCH" / str(day.date()) / "all.parquet"
        bars = pd.read_parquet(path, columns=["ticker"])
        raw_days.append(bars.loc[bars.ticker.isin(get_universe(day))].reset_index())
    raw = pd.concat(raw_days, ignore_index=True).sort_values(["ticker", "ts"])
    del raw_days
    next_bar = raw.groupby("ticker", sort=False).ts.shift(-1)
    raw["next_open_date"] = next_bar.dt.tz_localize(None).dt.normalize()

    # A residual also uses a factor return fitted across the stocks at that bar.
    # Wait for the last constituent's opening price before treating it as known.
    lead = _read("res_lead_returns", ["ticker"], end).reset_index()
    lead = lead.merge(raw, on=["ts", "ticker"], how="left", validate="one_to_one")
    del raw
    lead["next_open_date"] = lead.next_open_date.fillna(cutoff)
    lead["available"] = lead.groupby("ts").next_open_date.transform("max")
    lead = lead.sort_values(["ticker", "ts"])

    # build_target sums the next seven residual *rows for each ticker*. Follow
    # that same sequence even for a stock that leaves and later rejoins the index.
    by_stock = lead.groupby("ticker", sort=False).available
    realized = by_stock.shift(-1, fill_value=cutoff).to_numpy(copy=True)
    for step in range(2, 8):
        next_date = by_stock.shift(-step, fill_value=cutoff).to_numpy()
        np.maximum(realized, next_date, out=realized)
    return lead[["ts", "ticker"]].assign(label_end_date=realized)


def _read(name, columns, end):
    return pd.read_parquet(
        DATA / name / "1h_bar.parquet",
        columns=columns,
        filters=[("ts", ">=", START), ("ts", "<", end)],
    )


def load_validation_targets(end=HOLDOUT):
    """Return ts, ticker, ret and end_date, with all entry and exit prices before end."""
    end = pd.Timestamp(end)
    end = end.tz_localize(TIMEZONE) if end.tz is None else end.tz_convert(TIMEZONE)
    if not START < end <= HOLDOUT or end != end.normalize():
        raise ValueError("Use a midnight cutoff after training starts and no later than 2026-01-01.")
    exchange = mcal.get_calendar("XNYS")
    schedule = exchange.schedule(START.date(), (end - pd.Timedelta(days=1)).date())
    dates = schedule.index
    next_date = dates.to_series().shift(-1)
    early_closes = exchange.early_closes(schedule).index
    regular_pairs = dates[~dates.isin(early_closes) & ~next_date.isin(early_closes) & next_date.notna()]

    # Full sessions have seven bar labels, 10:00 through 16:00.
    hours = pd.to_timedelta(np.tile(range(10, 17), len(dates)), unit="h")
    clock = (dates.repeat(7) + hours).tz_localize(TIMEZONE)
    last_day = dates[-1].tz_localize(TIMEZONE)

    # The final 16:00 leading return would already use the next year's price.
    lead = _read("res_lead_returns", ["ticker", "ret"], last_day + pd.Timedelta(hours=16))
    lead = lead.pivot(columns="ticker", values="ret").reindex(clock)
    next_seven = lead.rolling(7, min_periods=7).sum().shift(-7)

    # Each leading return ends at the open of the following bar, so the
    # seventh return also needs the stock's eighth bar to exist on schedule.
    bars = _read("returns", ["ticker"], end)
    observed = bars.assign(exists=True).pivot(columns="ticker", values="exists")
    observed = observed.reindex(index=clock, columns=lead.columns).notna()
    next_seven = next_seven.where(lead.notna() & observed.shift(-8, fill_value=False))
    decision_dates = clock.tz_localize(None).normalize()
    next_seven = next_seven.loc[(clock.hour < 16) & decision_dates.isin(regular_pairs)]
    next_seven.index.name = "ts"

    # Keep the repo's saved target once its endpoints and value agree.
    stored = _read("target", ["ticker", "ret"], last_day).set_index("ticker", append=True)
    matched = stored.join(next_seven.stack().dropna().rename("check"), how="inner")
    np.testing.assert_allclose(matched["ret"], matched["check"], rtol=1e-6, atol=1e-9)
    targets = matched["ret"].reset_index()
    local_dates = targets["ts"].dt.tz_localize(None).dt.normalize()
    targets["end_date"] = local_dates.map(next_date)
    return targets
