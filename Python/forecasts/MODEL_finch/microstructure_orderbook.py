"""Three price-direction-free order-book scores from exact Nasdaq decision-minute snapshots."""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from .microstructure_features import FIRST, LAST, TZ

BOOK_SCORES = ["size_pressure", "exceptional_depth", "persistent_pressure"]


def build_orderbook(points_path, pressure_only=False):
    data = pd.read_parquet(points_path).set_index(["ts", "ticker"])
    schedule = mcal.get_calendar("XNYS").schedule(FIRST, LAST)
    sessions = schedule.index.tz_localize(TZ)
    full = schedule.market_close.dt.tz_convert(TZ).dt.hour == 16
    regular = sessions[full]
    data["exceptional_depth_raw"] = np.nan
    for hour in range(10, 16):
        # Both normals use exactly the same 20 prior normal exchange dates.
        # A missing side has no score. Depth is in split-adjusted share units.
        clock = (regular + pd.Timedelta(hours=hour)).rename("ts")
        at_hour = data.loc[data.index.get_level_values("ts").hour == hour]
        surprises = []
        for side in ["bid_depth", "ask_depth"]:
            current = at_hour[side].unstack().reindex(clock)
            normal = current.shift(1).rolling(20).median()
            surprises.append(np.log(current / normal))
        exceptional = (surprises[0] - surprises[1]).stack().dropna()
        data.loc[exceptional.index, "exceptional_depth_raw"] = exceptional

    # A balanced book has zero quoted directional pressure. Requiring three
    # scheduled observations preserves missing snapshots, including on short days.
    by_date = sessions.repeat(6) + pd.to_timedelta(np.tile(range(10, 16), len(sessions)), unit="h")
    pressure = (data.size_pressure_raw + data.count_pressure) * data.half_frac / 2
    consecutive = pressure.unstack().reindex(by_date.rename("ts"))
    data["persistent_pressure_raw"] = consecutive.rolling(3).mean().stack()
    for name in BOOK_SCORES:
        data[name] = data[f"{name}_raw"].groupby(level="ts").rank(pct=True) - 0.5
    if pressure_only:
        return data[["persistent_pressure"]].reset_index()
    keep = [*BOOK_SCORES, *[f"{name}_raw" for name in BOOK_SCORES],
            "split_mid", "half_frac", "next_mid_return", "next_mid_sector_resid"]
    return data[keep].reset_index()
