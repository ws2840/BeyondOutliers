"""Causal OHLCV/residual paths with fixed random three-bar convolutions."""

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pyarrow as pa
import pyarrow.parquet as pq

from forecasts.feature_gen_api import DATA_DIR as DATA
from market_data.universe import get_universe

TZ = "US/Eastern"
CHANNELS = ["body", "upper", "lower", "location", "volume", "intraday", "morning", "opening"]
KERNELS = np.random.default_rng(1201).normal(size=(3, len(CHANNELS), 12)).astype("float32")
KERNELS /= np.sqrt((KERNELS**2).sum(axis=(0, 1)))


def read_market(end_date):
    sessions = mcal.get_calendar("XNYS").schedule("2018-07-01", end_date)
    parts = []
    for date, session in sessions.iterrows():
        path = DATA / "XNAS.ITCH" / str(date.date()) / "all.parquet"
        cols = ["ticker", "open", "high", "low", "close", "volume", "split_factor"]
        bars = pd.read_parquet(path, columns=cols)
        eligible = bars.ticker.isin(get_universe(date)) & (bars.index.hour >= 10)
        bars = bars.loc[eligible & (bars.index <= session.market_close)]
        # Ratios within a bar do not require back-adjustment of historic prices.
        op, hi, lo, cl = (bars[name].where(bars[name] > 0) for name in ["open", "high", "low", "close"])
        span = hi - lo
        parts.append(pd.DataFrame({
            "ticker": bars.ticker, "body": np.log(cl / op),
            "upper": np.log(hi / np.maximum(op, cl)), "lower": np.log(np.minimum(op, cl) / lo),
            "span": np.log(hi / lo),
            "location": ((2 * cl - hi - lo) / span.where(span > 0)).where(span > 0, 0),
            "shares": bars.volume / bars.split_factor.where(bars.split_factor > 0),
        }, index=bars.index))
    bars = pd.concat(parts)
    lo, hi = bars.index.min(), bars.index.max()
    lag = pd.read_parquet(DATA / "res_lag_returns/1h_bar.parquet", columns=["ticker", "ret"],
                          filters=[("ts", ">=", lo), ("ts", "<=", hi)]).pivot(columns="ticker", values="ret")
    # Exclude a next-morning residual if its previous session was shortened.
    short = sessions.market_close.dt.tz_convert(TZ).dt.hour.lt(16)
    after_short = sessions.index[short.shift(1, fill_value=False)].tz_localize(TZ)
    lag.loc[lag.index.isin(after_short + pd.Timedelta(hours=10))] = np.nan
    return bars, lag


def channels(bars, lag):
    def wide(name):
        return bars.pivot(columns="ticker", values=name).astype("float32")

    def prior_median(frame):
        pieces = [group.shift(1).rolling(20, min_periods=15).median()
                  for _, group in frame.groupby(frame.index.hour)]
        return pd.concat(pieces).sort_index().astype("float32")

    span = wide("span")
    scale = prior_median(span).where(lambda x: x > 0)
    fields = [(wide(name) / scale).clip(-5, 5) for name in ["body", "upper", "lower"]]
    fields.append(wide("location").clip(-1, 1))
    volume = wide("shares")
    typical = prior_median(volume).where(lambda x: x > 0)
    fields.append(np.log(volume.where(volume > 0) / typical).clip(-4, 4))
    residual = lag.reindex_like(span)
    normal = prior_median(residual.abs()).where(lambda x: x > 0)
    z = (residual / normal).clip(-5, 5)
    opening = span.index.hour == 10
    fields.extend([z.mask(opening[:, None].repeat(z.shape[1], axis=1), 0),
                   z.mask((~opening)[:, None].repeat(z.shape[1], axis=1), 0)])
    arrays = [frame.to_numpy(dtype="float32") for frame in fields]
    arrays.append(np.broadcast_to(opening[:, None], span.shape).astype("float32"))
    return span.index, span.columns, np.stack(arrays, axis=2)


def path_blocks(times, tickers, values):
    """Process at most 250 decision bars at a time. No future bar enters a window."""
    def prefix(arr):
        return np.concatenate([np.zeros_like(arr[:1]), np.cumsum(arr, axis=0)])

    for start in range(34, len(times), 250):
        stop = min(start + 250, len(times))
        x = values[start - 34:stop]
        complete = np.isfinite(x).all(axis=2)
        counts = prefix(complete.astype("int32"))
        t = np.arange(34, len(x))
        keep = (counts[t + 1] - counts[t - 34] == 35) & (times[start:stop].hour < 16)[:, None]
        row, stock = np.nonzero(keep)
        if not len(row):
            continue
        valid = np.nan_to_num(x, nan=0.)
        activation = np.zeros((*x.shape[:2], KERNELS.shape[-1]), dtype="float32")
        activation[2:] = np.maximum(0, sum(valid[k:len(valid)-2+k] @ KERNELS[k] for k in range(3)))
        # Float64 running totals keep the answer independent of chunk starting point.
        conv = prefix(activation.astype(float))
        raw = prefix(valid.astype(float))
        out = {"ts": times[start:stop][row], "ticker": tickers.to_numpy()[stock]}
        def add(prefix_name, arr):
            for j in range(arr.shape[-1]):
                out[f"{prefix_name}_{j}"] = arr[row, stock, j].astype("float32")

        add("last", activation[t])
        for length in [7, 35]:
            first = t - length + 3  # first valid local three-bar convolution
            middle = first + (length - 2) // 2
            add(f"h{length}_early", (conv[middle] - conv[first]) / ((length - 2) // 2))
            add(f"h{length}_late", (conv[t+1] - conv[middle]) / ((length - 2) - (length - 2) // 2))
            add(f"h{length}_mean", (raw[t+1] - raw[t-length+1]) / length)
        yield pd.DataFrame(out)


def generate(cache):
    bars, lag = read_market("2025-12-31")
    ts, symbols, values = channels(bars, lag)
    del bars, lag
    path = cache / "features.parquet"
    writer = None
    try:
        for block in path_blocks(ts, symbols, values):
            table = pa.Table.from_pandas(block, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer:
            writer.close()

    # Read the historical input again with a much earlier end date; then cut
    # the last session at 13:00. Compare with both full-data timestamps.
    bars, lag = read_market("2019-05-15")
    for cutoff in [pd.Timestamp("2019-05-15 10:00", tz=TZ), pd.Timestamp("2019-05-15 13:00", tz=TZ)]:
        clock, names, array = channels(bars.loc[bars.index <= cutoff], lag.loc[lag.index <= cutoff])
        window = next(path_blocks(clock[-35:], names, array[-35:])).set_index("ticker").sort_index()
        full = pd.read_parquet(path, filters=[("ts", "==", cutoff)]).set_index("ticker").sort_index()
        pd.testing.assert_index_equal(window.index, full.index)
        np.testing.assert_allclose(window.drop(columns="ts"), full.drop(columns="ts"), atol=3e-6)
        print(f"Prefix check: {cutoff}, {len(full)} tickers", flush=True)
