"""
Spread-cost book for a forecast file: once a day at one decision hour, go long the top and short the bottom of the
cross-section ($0.50 per side, equal weight), mark at the quote midpoint x split factor, and pay turnover x the quoted
half spread over the midpoint (data/spread/1h_bar.parquet, the BBO at the decision minute). No impact, borrow or
dividends.

Two books are reported for each forecast:
- daily quintile book: rebalance to the top/bottom fifth every day (the usual 10:00 cost check);
- smoothed + buffer: EMA of the daily score across days (half-life 2 days), enter in the top/bottom 10%, exit when
  the score crosses the median, at 15:00. Chosen on 2020-2022 from a pre-declared grid (hour 10/12/15, half-life
  0/2/5, entry 5/10/20%, exit 20/50%) and confirmed on 2023-2024; 2025 is reference only.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.forecast_gen_api import DATA_DIR

TZ = "US/Eastern"
PERIODS = {"2020-22 (select)": ("2020", "2022"), "2023-24 (confirm)": ("2023", "2024"), "2020-24": ("2020", "2024"),
           "2025 (reference)": ("2025", "2025")}
BOOKS = {"daily quintile book": dict(half_life=0, enter=0.2, exit=0.2),
         "smoothed + buffer": dict(half_life=2, enter=0.1, exit=0.5)}


def quotes(hour, start="2020-01-01", end="2026-01-01"):
    """Marks (mid x split factor) and half spread / mid at `hour`, as wide date x ticker frames."""
    q = pd.read_parquet(DATA_DIR / "spread" / "1h_bar.parquet",
                        filters=[("ts", ">=", pd.Timestamp(start, tz=TZ)), ("ts", "<", pd.Timestamp(end, tz=TZ))])
    q = q[(q.ts.dt.hour == hour) & (q.ts.dt.minute == 0) & (q.bid > 0) & (q.ask > q.bid)].copy()
    q["mid"] = (q.bid + q.ask) / 2
    q["hs"] = q.half_spread / q.mid
    q["date"] = q.ts.dt.tz_localize(None).dt.normalize()
    splits = []
    for day in mcal.get_calendar("XNYS").schedule(start, pd.Timestamp(end) - pd.Timedelta(days=1)).index:
        path = DATA_DIR / "XNAS.ITCH" / str(day.date()) / "all.parquet"
        if path.exists():
            ts = (day.tz_localize(TZ) + pd.Timedelta(hours=hour)).as_unit("ns")
            s = pd.read_parquet(path, columns=["ticker", "split_factor"], filters=[("ts", "==", ts)])
            splits.append(s.assign(date=day))
    q = q.merge(pd.concat(splits, ignore_index=True), on=["date", "ticker"], how="left")
    q["mark"] = q.mid * q.split_factor.where(q.split_factor > 0)
    return q.pivot(index="date", columns="ticker", values="mark"), q.pivot(index="date", columns="ticker", values="hs")


def run_book(score, marks, spreads, enter, exit):
    """score, marks, spreads: aligned date x ticker arrays. Returns daily gross, cost, turnover."""
    fwd = np.vstack([marks[1:] / marks[:-1] - 1, np.full((1, marks.shape[1]), np.nan)])
    fwd = np.where(np.isfinite(fwd) & (np.abs(fwd) < 1), fwd, 0.0)
    hs = np.where(np.isfinite(spreads), spreads, np.nanmedian(spreads))
    w = np.zeros(marks.shape[1])
    rows = np.zeros((len(marks), 3))
    for t in range(len(marks)):
        ok = np.isfinite(score[t]) & np.isfinite(marks[t]) & np.isfinite(spreads[t])
        target = np.zeros_like(w)
        if ok.sum() > 50:
            pct = np.full_like(w, np.nan)
            pct[ok] = (score[t][ok].argsort().argsort() + 0.5) / ok.sum()
            longs = ok & ((pct >= 1 - enter) | ((w > 0) & (pct >= 1 - exit)))
            shorts = ok & ((pct <= enter) | ((w < 0) & (pct <= exit)))
            target[longs], target[shorts] = 0.5 / longs.sum(), -0.5 / shorts.sum()
        stuck = ~np.isfinite(marks[t]) & (w != 0)  # no quote: cannot trade the name today
        target[stuck] = w[stuck]
        turnover = np.abs(target - w)
        rows[t] = [(target * fwd[t]).sum(), (turnover * hs[t]).sum(), turnover.sum()]
        w = target
    return rows[:-1]


def cost_books(forecasts, hours=(10, 15)):
    """forecasts: {name: DataFrame indexed by ts with symbol, forecast}. Returns summary and daily books."""
    summary, daily = [], {}
    for hour in hours:
        marks, spreads = quotes(hour)
        for name, f in forecasts.items():
            f = f[f.index.hour == hour]
            wide = (f.assign(date=f.index.tz_localize(None).normalize()).reset_index()
                    .pivot(index="date", columns="symbol", values="forecast"))
            wide = wide.sub(wide.mean(axis=1), axis=0).div(wide.std(axis=1), axis=0)
            dates, tickers = marks.index, marks.columns.union(wide.columns)
            m, s = marks.reindex(columns=tickers).to_numpy(), spreads.reindex(columns=tickers).to_numpy()
            for book, p in BOOKS.items():
                score = wide if p["half_life"] == 0 else wide.ewm(halflife=p["half_life"], ignore_na=True).mean().where(wide.notna())
                rows = run_book(score.reindex(index=dates, columns=tickers).to_numpy(), m, s, p["enter"], p["exit"])
                d = pd.DataFrame(rows, index=dates[:-1], columns=["gross", "cost", "turnover"])
                d["net"] = d.gross - d.cost
                daily[(name, hour, book)] = d
                for period, (a, b) in PERIODS.items():
                    x = d.loc[a:b]
                    summary.append(dict(forecast=name, hour=f"{hour}:00", book=book, period=period,
                                        gross_bp=1e4 * x.gross.mean(), cost_bp=1e4 * x.cost.mean(),
                                        net_bp=1e4 * x.net.mean(), turnover=x.turnover.mean(),
                                        net_sharpe=x.net.mean() / x.net.std() * np.sqrt(252)))
    return pd.DataFrame(summary), pd.concat(daily, names=["forecast", "hour", "book", "date"])


def buffered_book_by_year(daily):
    """Annual figures for the selected Finch book, from the same daily returns as the period table."""
    buffered = daily.loc[("finch", 15, "smoothed + buffer")]
    years = buffered.groupby(buffered.index.year)
    annual = years[["gross", "cost", "net"]].mean() * 10_000
    annual["sharpe"] = years.net.mean() / years.net.std() * np.sqrt(252)
    annual["turnover"] = years.turnover.mean()
    return annual.rename_axis("date")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "forecasts" / "finch" / "costs")
    args = parser.parse_args()
    fc = {name: pd.read_parquet(DATA_DIR / "forecasts" / name / "forecast.parquet") for name in ["finch", "chihuahuan_raven"]}
    summary, daily = cost_books(fc)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "cost_books.csv", index=False)
    daily.reset_index().to_parquet(args.out / "cost_books_daily.parquet")
    buffered_book_by_year(daily).to_csv(args.out / "buffered_book_by_year.csv")
    print(summary.round(2).to_string())
