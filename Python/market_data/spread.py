"""Download daily Nasdaq BBOs and sample spreads at exact decision hours."""
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import databento as db
import exchange_calendars as xcals
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .universe import get_universe
else:
    from universe import get_universe

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "spread"
DATASET = "XNAS.ITCH"
SCHEMA = "bbo-1m"
UNDEF_PRICE = 2**63 - 1  # DBN price for a side with no quote
TZ = "US/Eastern"  # same convention as DatabentoAdapter hourly bars
MINUTE = timedelta(minutes=1)
RAW_META = b"beyondoutliers_bbo"


def download_spread_data(start_date="2019-05-01", end_date="2026-01-01", *, output_dir=OUTPUT_DIR, client=None) -> list[Path]:
    """Cache the raw BBO ending at each decision hour for the sessions in [start_date, end_date)."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start >= end:
        raise ValueError("end_date is exclusive and must follow start_date")
    calendar = xcals.get_calendar("XNYS", start=start - timedelta(days=7), end=end + timedelta(days=7))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths, missing = [], {}
    for day, session in calendar.schedule.loc[start:end - timedelta(days=1)].iterrows():
        path, request, info = _daily_raw(root, day, session)
        if info is None:
            missing[path] = request
        else:
            target = root / path.name
            if path != target and target.exists():  # Preserve an older hourly pilot file at the root.
                target = path
            current = info.get("version") == 3 and info.get("selection") == "exact_decision_minutes"
            if path != target or not current or "job_id" in info:
                _write_decision_raw(target, pq.read_table(path), request, info.get("compressed_dbn_bytes"))
            path = target
        paths.append(path)
    def save_day(path, request):
        """Pay only for the decision minutes: one 1-minute request per hour (ts_recv = minute end)."""
        parts = []
        for hour in _decision_hours(request):
            minute = dict(request, start=hour.isoformat(), end=(hour + MINUTE).isoformat())
            for attempt in range(5):  # retry transient server errors such as 504 gateway timeouts
                try:
                    parts.append(client.timeseries.get_range(**minute).to_df(price_type="fixed", pretty_ts=False))
                    break
                except db.BentoServerError:
                    if attempt == 4:
                        raise
                    time.sleep(30)
        raw = pd.concat(parts).reset_index()  # keep ts_recv, the DBN index
        _write_decision_raw(path, pa.Table.from_pandas(raw, preserve_index=False), request, None)

    if missing:
        if client is None:
            client = db.Historical()
        # Each request waits ~5 s on Databento, so fetch days in parallel. A day is written atomically,
        # so a rerun skips finished days.
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(lambda item: save_day(*item), missing.items()))
    return paths


def build_hour_bar_spread(start_date="2019-05-01", end_date="2026-01-01", *, output_dir=OUTPUT_DIR) -> Path:
    """Build 1h_bar.parquet from exact minute BBOs. Replace only the sessions in [start_date, end_date)."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    calendar = xcals.get_calendar("XNYS", start=start - timedelta(days=7), end=end + timedelta(days=7))
    root = Path(output_dir)
    daily = []
    for day, session in calendar.schedule.loc[start:end - timedelta(days=1)].iterrows():
        raw, request, _ = _daily_raw(root, day, session)
        daily.append(_hourly_spreads(raw, request))
    bars = pd.concat(daily, ignore_index=True)

    path = root / "1h_bar.parquet"
    # Serialize range replacements so two concurrent monthly runs preserve each other's rows.
    with closing(sqlite3.connect(root / "jobs.sqlite3", timeout=30)) as journal, journal:
        journal.execute("BEGIN IMMEDIATE")
        if path.exists():
            previous = pd.read_parquet(path)
            previous["ts"] = previous["ts"].dt.tz_convert(TZ)  # normalize older America/New_York bars before concat
            keep = (previous["ts"] < start.tz_localize(TZ)) | (previous["ts"] >= end.tz_localize(TZ))
            bars = pd.concat([previous.loc[keep], bars], ignore_index=True)
        bars = bars.sort_values(["ts", "ticker"], ignore_index=True)
        with TemporaryDirectory(dir=root) as folder:
            tmp = Path(folder) / path.name
            bars.to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(path)
    return path


def _daily_raw(root, day, session):
    """Locate a daily raw file and verify its feed, trading window and point-in-time universe."""
    tickers = get_universe(day.date())
    if not tickers:
        raise ValueError(f"Empty universe for {day.date()}")
    # The first regular minute ends at 09:31. The exclusive API end includes the close label.
    request = dict(dataset=DATASET, schema=SCHEMA, stype_in="raw_symbol", symbols=tickers,
                   start=(session.open + MINUTE).isoformat(), end=(session.close + MINUTE).isoformat())
    target = root / f"{day.date()}.parquet"
    legacy = root / "raw" / target.name
    for path in (target, legacy):
        if not path.is_file():
            continue
        metadata = pq.read_schema(path).metadata or {}
        if RAW_META not in metadata:  # Some 2018 pilot files at the root are already hourly bars.
            continue
        info = json.loads(metadata[RAW_META])
        stored = info["request"]
        if (any(stored[field] != request[field] for field in ("dataset", "schema", "stype_in", "symbols"))
                or any(pd.Timestamp(stored[field]) != pd.Timestamp(request[field]) for field in ("start", "end"))):
            raise ValueError(f"Raw BBO file does not match this session: {path}")
        return path, request, info
    if target.exists() or legacy.exists():
        raise ValueError(f"No raw BBO file for {day.date()}; an existing Parquet is not a minute quote cache")
    return target, request, None


def _decision_hours(request):
    """Decision hours 10:00..15:00 inside the session; the request end is one minute after the close."""
    first = (pd.Timestamp(request["start"]) - MINUTE).tz_convert(TZ).ceil("h")
    close = (pd.Timestamp(request["end"]) - MINUTE).tz_convert(TZ)
    hours = pd.date_range(first, close, freq="h", inclusive="left")
    return hours[(hours.hour >= 10) & (hours.hour <= 15)]


def _decision_quotes(table, request):
    """Select each member's final quote at an exact decision hour, timestamped at minute end."""
    if "ts_recv" in table.column_names:  # freshly decoded DBN or a pre-v3 cache
        ts = table["ts_recv"].cast(pa.int64()).cast(pa.timestamp("ns", tz=TZ))
        old_times = [name for name in ("ts_recv", "ts_event") if name in table.column_names]
        table = table.drop_columns(old_times).add_column(0, "ts", ts)

    hours = _decision_hours(request)
    # ts_recv = 10:00 labels [09:59, 10:00). No exact quote means no row.
    keys = table.select(["ts", "symbol"]).to_pandas(ignore_metadata=True)
    keep = keys["ts"].isin(hours) & keys["symbol"].isin(request["symbols"])
    keep &= ~keys.duplicated(["ts", "symbol"], keep="last")
    return table.filter(pa.array(keep.to_numpy()))


def _write_decision_raw(path, table, request, compressed_dbn_bytes):
    """Write original DBN fields for exact decision minutes, with public cache metadata."""
    selected = _decision_quotes(table, request)
    info = dict(version=3, selection="exact_decision_minutes", rows=selected.num_rows, request=request,
                price_scale_usd=1e-9, undef_price=UNDEF_PRICE,
                timestamps="ts = BBO minute end in US/Eastern")
    if compressed_dbn_bytes is not None:
        info["compressed_dbn_bytes"] = compressed_dbn_bytes  # size of the original full-session download
    # Store ts first for Parquet readers and mark it as a DatetimeIndex for pandas.
    frame = selected.to_pandas(ignore_metadata=True).set_index("ts")
    metadata = pa.Schema.from_pandas(frame, preserve_index=True).metadata
    metadata[RAW_META] = json.dumps(info).encode()
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        pq.write_table(selected.replace_schema_metadata(metadata), tmp, compression="zstd")
        tmp.replace(path)


def _hourly_spreads(path, request):
    """Build prices and half-spreads from the same decision-minute rows as the daily raw file."""
    with pq.ParquetFile(path) as daily:
        clock = "ts" if "ts" in daily.schema_arrow.names else "ts_recv"
        table = daily.read(columns=[clock, "symbol", "bid_px_00", "ask_px_00"])
    bars = _decision_quotes(table, request).to_pandas(ignore_metadata=True)
    bars = bars.rename(columns={"symbol": "ticker", "bid_px_00": "bid", "ask_px_00": "ask"})
    bars["ticker"] = bars["ticker"].astype(object)
    prices = bars[["bid", "ask"]]
    bars[["bid", "ask"]] = prices.mask(prices == UNDEF_PRICE).astype(float) / 1e9
    bid, ask = bars["bid"], bars["ask"]
    valid = bid.gt(0) & ask.gt(0) & ask.ge(bid)
    bars["half_spread"] = (ask - bid).round(9).where(valid) / 2  # one-way cost, dollars per share
    return bars[["ts", "ticker", "bid", "ask", "half_spread"]]


if __name__ == "__main__":
    download_spread_data()  # full history: 2019-05-01 .. 2025-12-31 (end exclusive)
    print(build_hour_bar_spread())
