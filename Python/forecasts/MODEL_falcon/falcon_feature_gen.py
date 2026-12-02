"""Falcon's daily True Range UMR, lagged one NYSE session for hourly forecasts.

Daily return is the mean of available regular-session hourly lag residuals.
A day with no bars is missing; short sessions and partly observed days are kept.
TR is max(H-L, |H-C_prev|, |L-C_prev|) / C_prev. Daily UMR input is
(10-session mean TR including today - today's TR) * daily residual return.
The 60-session UMR uses a 30-session exponential half-life, then removes
log-size, sector, and negative-day-share exposures cross-sectionally.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

sys.path.append(str(Path(__file__).resolve().parents[2]))
from forecasts.feature_gen_api import DATA_DIR, FORECAST_OUT_DIR, FeatureGen
from market_data.universe import get_universe

RISK_DAYS = 10
SIGNAL_DAYS = 60
HALF_LIFE = 30
SECTORS = [
    "gics_energy", "gics_materials", "gics_industrials",
    "gics_consumer_discretionary", "gics_consumer_staples", "gics_health_care",
    "gics_financials", "gics_information_technology",
    "gics_communication_services", "gics_utilities",
]


def _weighted_60_day(values: pd.DataFrame) -> pd.DataFrame:
    """A 60-session weighted mean, requiring each market session to be observed."""
    weights = 2.0 ** (-np.arange(SIGNAL_DAYS) / HALF_LIFE)
    weights /= weights.sum()
    data = values.to_numpy(float)
    out = np.full(data.shape, np.nan)
    for col in range(data.shape[1]):
        x = data[:, col]
        if len(x) < SIGNAL_DAYS:
            continue
        valid = np.isfinite(x)
        sums = np.convolve(np.where(valid, x, 0.0), weights, mode="valid")
        complete = np.convolve(valid.astype(int), np.ones(SIGNAL_DAYS, int), mode="valid") == SIGNAL_DAYS
        out[SIGNAL_DAYS - 1:, col] = np.where(complete, sums, np.nan)
    return pd.DataFrame(out, index=values.index, columns=values.columns)


def _zscore(x: pd.Series) -> pd.Series:
    """Winsorize at three cross-sectional standard deviations, then standardize."""
    x = x.astype(float)
    mean, sd = x.mean(), x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=x.index)
    x = x.clip(mean - 3 * sd, mean + 3 * sd)
    return (x - x.mean()) / x.std(ddof=0)


class FalconFeatureGen(FeatureGen):
    def __init__(self, start="2020-01-01", end="2025-12-30"):
        super().__init__("falcon", "feature1", start, end)
        self.start, self.end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        # At least 10 risk sessions plus 60 UMR sessions before the first output.
        self.warmup = (pd.Timestamp(start) - pd.Timedelta(days=160)).date()

    def _schedule(self):
        schedule = mcal.get_calendar("XNYS").schedule(self.warmup, self.end)
        schedule.index = schedule.index.date
        schedule["close_hour"] = schedule.market_close.dt.tz_convert("US/Eastern").dt.hour
        return schedule

    def _daily_prices(self, schedule):
        daily = []
        for path in sorted((DATA_DIR / "XNAS.ITCH").glob("*/all.parquet")):
            day = pd.Timestamp(path.parent.name).date()
            if day < self.warmup or day > self.end or day not in schedule.index:
                continue
            bars = pd.read_parquet(path, columns=["ticker", "high", "low", "close", "adjust_factor"])
            bars = bars[(bars.index.hour >= 10) & (bars.index.hour <= schedule.at[day, "close_hour"])].sort_index()
            if bars.empty:
                continue
            factor = bars.adjust_factor.where(bars.adjust_factor > 0)
            adjusted = pd.DataFrame({
                "ticker": bars.ticker.to_numpy(),
                "high": (bars.high * factor).to_numpy(),
                "low": (bars.low * factor).to_numpy(),
                "close": (bars.close * factor).to_numpy(),
            }).dropna(subset=["ticker", "high", "low", "close"])
            frame = adjusted.groupby("ticker", sort=False).agg(
                high=("high", "max"), low=("low", "min"), close=("close", "last"))
            frame["day"] = day
            daily.append(frame.reset_index())
        if not daily:
            raise FileNotFoundError("No cached XNAS.ITCH bars in the requested window")
        prices = pd.concat(daily, ignore_index=True).sort_values(["ticker", "day"])
        previous_close = prices.groupby("ticker").close.shift(1)
        previous_day = prices.groupby("ticker").day.shift(1)
        ordinal = {day: i for i, day in enumerate(schedule.index)}
        consecutive = (prices.day.map(ordinal) - previous_day.map(ordinal)).eq(1)
        true_range = pd.concat([
            prices.high - prices.low,
            (prices.high - previous_close).abs(),
            (prices.low - previous_close).abs(),
        ], axis=1).max(axis=1) / previous_close
        prices["tr"] = true_range.where(consecutive & previous_close.gt(0))
        return prices.set_index(["day", "ticker"])[["tr"]]

    def _daily_returns(self, schedule):
        lower = pd.Timestamp(self.warmup, tz="US/Eastern")
        upper = pd.Timestamp(self.end, tz="US/Eastern") + pd.Timedelta(days=1)
        lag = pd.read_parquet(DATA_DIR / "res_lag_returns" / "1h_bar.parquet",
                              filters=[("ts", ">=", lower), ("ts", "<", upper)]).reset_index()
        lag["day"] = lag.ts.dt.date
        close_hour = lag.day.map(schedule.close_hour)
        lag = lag[close_hour.notna() & lag.ts.dt.hour.ge(10) & lag.ts.dt.hour.le(close_hour)]
        return lag.groupby(["day", "ticker"]).agg(
            daily_ret=("ret", "mean"), n_bars=("ret", "count"))

    def _daily_umr(self, schedule):
        daily = self._daily_prices(schedule).join(self._daily_returns(schedule), how="inner")
        sessions = pd.Index(schedule.index, name="day")
        risk = daily.tr.unstack("ticker").reindex(sessions)
        ret = daily.daily_ret.unstack("ticker").reindex(index=sessions, columns=risk.columns)
        risk_gap = risk.rolling(RISK_DAYS, min_periods=RISK_DAYS).mean() - risk
        raw = _weighted_60_day(risk_gap * ret)
        risk_neg = risk_gap.lt(0).where(risk_gap.notna()).rolling(SIGNAL_DAYS, min_periods=SIGNAL_DAYS).mean()
        ret_neg = ret.lt(0).where(ret.notna()).rolling(SIGNAL_DAYS, min_periods=SIGNAL_DAYS).mean()
        return pd.DataFrame({
            "umr_raw": raw.stack(future_stack=True),
            "risk_negative_share": risk_neg.stack(future_stack=True),
            "return_negative_share": ret_neg.stack(future_stack=True),
        }).dropna().reset_index()

    @staticmethod
    def _exposures(month_end):
        stem = str(month_end)
        cap = pd.read_parquet(DATA_DIR / "beta" / f"{stem}.parquet",
                              columns=["ticker", "market_equity"]).set_index("ticker")
        sectors = pd.read_parquet(DATA_DIR / "beta_loading" / f"{stem}.parquet",
                                  columns=["ticker", *SECTORS]).set_index("ticker")
        sector = sectors.idxmax(axis=1).where(sectors.sum(axis=1).eq(1))
        return cap.assign(sector=sector).loc[lambda x: ~x.index.duplicated(keep=False)]

    def _neutralize(self, signals):
        """Report equation (6): remove size, sector and negative-day shares."""
        cache, frames = {}, []
        for day, block in signals.groupby("day", sort=True):
            month_end = (pd.Timestamp(day) - pd.offsets.MonthEnd(1)).date()
            if month_end not in cache:
                cache[month_end] = self._exposures(month_end)
            data = block.set_index("ticker").join(cache[month_end], how="inner")
            data = data[data.market_equity.gt(0) & data.sector.notna()].copy()
            if len(data) < 25:
                continue
            sectors = pd.get_dummies(data.sector, dtype=float)
            x = np.column_stack([
                np.ones(len(data)), np.log(data.market_equity.to_numpy(float)),
                data[["risk_negative_share", "return_negative_share"]].to_numpy(float),
                sectors.iloc[:, 1:].to_numpy(float),
            ])
            y = data.umr_raw.to_numpy(float)
            data["umr"] = _zscore(pd.Series(y - x @ np.linalg.lstsq(x, y, rcond=None)[0], index=data.index))
            data["umr_raw_z"] = _zscore(data.umr_raw)
            data["day"] = day
            frames.append(data.reset_index()[["day", "ticker", "umr", "umr_raw", "umr_raw_z"]])
        if not frames:
            raise ValueError("No UMR signals with valid size and sector exposures")
        return pd.concat(frames, ignore_index=True).dropna(subset=["umr"])

    def _feature(self) -> pd.DataFrame:
        schedule = self._schedule()
        signals = self._neutralize(self._daily_umr(schedule))
        by_day = {day: block for day, block in signals.groupby("day", sort=False)}
        sessions = list(schedule.index)
        previous = dict(zip(sessions[1:], sessions[:-1]))
        frames = []
        for day in self._trading_days:
            source_day = previous.get(day)
            if source_day not in by_day:
                continue
            block = by_day[source_day]
            block = block[block.ticker.isin(get_universe(day))]
            for hour in range(10, min(15, schedule.at[day, "close_hour"]) + 1):
                frame = block[["ticker", "umr", "umr_raw", "umr_raw_z"]].copy()
                frame["ts"] = pd.Timestamp(day, tz="US/Eastern") + pd.Timedelta(hours=hour)
                frame["source_day"] = source_day
                frames.append(frame)
        if not frames:
            raise ValueError("No Falcon features available for the forecast dates")
        return (pd.concat(frames, ignore_index=True).set_index("ts")
                [["ticker", "umr", "umr_raw", "umr_raw_z", "source_day"]]
                .sort_index(kind="stable"))

    def gen(self):
        feature = self._feature()
        out = FORECAST_OUT_DIR / "falcon"
        out.mkdir(parents=True, exist_ok=True)
        feature.to_parquet(out / "feature1.parquet", compression="zstd")
        return feature


if __name__ == "__main__":
    FalconFeatureGen().gen()
