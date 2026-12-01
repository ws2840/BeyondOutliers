"""Frozen M4 feature generator; uses the exact research 04/06/08/10 conventions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from forecasts.feature_gen_api import FeatureGen, DATA_DIR

HERE = Path(__file__).resolve().parent
RAW = HERE
MODEL = 'racoon'
EMA = 'res_ema4'
# Original baseline features determine eligibility, not M4 prediction inputs.
FEATURES = ['stock_1h', 'stock_1d', 'relative_sector', 'sector_1h', 'market_1h', 'market_beta']
FINAL_FEATURES = ['res_1h', 'res_1d', 'res_ema4', 'ema_x_yield_change', 'ema_x_yield_vol']

def load_returns(start, end):
    df = pd.read_parquet(DATA_DIR / "returns" / "1h_bar.parquet").reset_index()
    if df["ts"].dt.tz is None:
        raise ValueError("Expected timezone-aware ts in returns")
    df["ts"] = df["ts"].dt.tz_convert("US/Eastern")
    df["day"] = df["ts"].dt.tz_localize(None).dt.normalize()
    df = df.loc[df["day"].between(start, end), ["ts", "ticker", "ret", "day"]].copy()
    df = df.rename(columns={"ret": "stock_1h"})
    if df.duplicated(["ts", "ticker"]).any():
        raise ValueError("Duplicate stock-return keys")
    return df

def load_exposures(months):
    frames = []
    for eom in sorted(pd.to_datetime(months)):
        path = DATA_DIR / "beta_loading" / f"{eom:%Y-%m-%d}.parquet"
        if not path.exists():
            print(f"Warning: missing loading file {path.name}")
            continue
        d = pd.read_parquet(path)
        sector_cols = [c for c in d.columns if c.startswith("gics_")]
        if not sector_cols:
            raise ValueError(f"No GICS columns in {path.name}")
        flags = d[sector_cols].eq(1)
        # Only stocks with one unambiguous sector enter the sector baseline.
        d["sector"] = flags.idxmax(axis=1).where(flags.sum(axis=1).eq(1))
        d["eom"] = eom
        frames.append(d[["ticker", "eom", "sector", "beta"]].rename(
            columns={"beta": "beta_exposure"}))
    if not frames:
        raise ValueError("No monthly beta_loading files found")
    out = pd.concat(frames, ignore_index=True)
    if out.duplicated(["ticker", "eom"]).any():
        raise ValueError("Duplicate monthly loading keys")
    return out

def load_market(stock, start, end, source):
    if source == "spy":
        out = stock.loc[stock["ticker"].eq("SPY"), ["ts", "stock_1h"]].rename(
            columns={"stock_1h": "market_1h"})
        if out.empty:
            raise ValueError("SPY not found in returns; use --market-source country")
    else:
        frames = []
        for path in sorted((DATA_DIR / "factor_returns").glob("*.parquet")):
            day = pd.Timestamp(path.stem)
            if not start <= day <= end:
                continue
            # Historical factor returns, NOT lead_factor_returns.
            f = pd.read_parquet(path, columns=["country"])
            ts = pd.DatetimeIndex(f.index)
            if ts.tz is None:
                raise ValueError(f"Expected timezone-aware factor index: {path.name}")
            frames.append(pd.DataFrame({"ts": ts.tz_convert("US/Eastern"),
                                        "market_1h": f["country"].to_numpy()}))
        if not frames:
            raise ValueError("No factor_returns files found for requested dates")
        out = pd.concat(frames, ignore_index=True)
    if out["ts"].duplicated().any():
        raise ValueError("Duplicate market-return timestamps")
    return out

def add_stock_1d(stock, schedule, return_kind):
    """Seven consecutive regular-session bars, including the latest known bar.

    Strictly omit windows on/after half days; do not bridge missing bars.
    10:00 is the project's overnight-containing bar, not a pure 60-min return.
    """
    close_hour = schedule["market_close"].dt.tz_convert("US/Eastern").dt.hour
    is_regular = close_hour.eq(16)
    session_id = pd.Series(np.arange(len(schedule)), index=schedule.index)
    hours = stock["ts"].dt.hour
    if not (stock["ts"].dt.minute.eq(0) & stock["ts"].dt.second.eq(0)).all():
        raise ValueError("Expected hourly timestamps on the hour")
    stock = stock.loc[hours.between(10, 16) &
                      hours.le(stock["day"].map(close_hour))].copy()
    stock["bar_id"] = stock["day"].map(session_id) * 7 + stock["ts"].dt.hour - 10
    stock = stock.sort_values(["ticker", "ts"]).reset_index(drop=True)
    g = stock.groupby("ticker", sort=False)
    contiguous = stock["bar_id"].sub(g["bar_id"].shift(6)).eq(6)
    regular_window = stock["day"].map(is_regular).fillna(False) & stock["day"].map(
        is_regular.shift(1, fill_value=False)).fillna(False)
    if return_kind == "sum":
        # Additive convention; appropriate for log returns or small-return approximation.
        roll = g["stock_1h"].rolling(7, min_periods=7).sum()
    else:
        # Exact compounding for simple returns.
        if (stock["stock_1h"] <= -1).any():
            raise ValueError("Cannot compound returns <= -100% using log1p")
        stock["log_gross"] = np.log1p(stock["stock_1h"])
        roll = stock.groupby("ticker", sort=False)["log_gross"].rolling(7, min_periods=7).sum()
        roll = np.expm1(roll)
        stock = stock.drop(columns="log_gross")
    stock["stock_1d"] = roll.reset_index(level=0, drop=True).where(contiguous & regular_window)
    return stock.drop(columns="bar_id")

def select_decisions(stock, schedule, start, end, timing):
    if timing == "intraday":
        result = stock.loc[stock["ts"].dt.hour.between(10, 15) &
                           stock["day"].between(start, end)].copy()
    else:
        # The most recent completed regular-session close is the only signal
        # used for every hourly decision on the following trading day.
        days = schedule.index
        next_day = pd.Series(days[1:], index=days[:-1])
        result = stock.loc[stock["ts"].dt.hour.eq(16)].copy()
        result["day"] = result["day"].map(next_day)
        result = result.loc[result["day"].between(start, end)].copy()
        parts = []
        for h in range(10, 16):
            part = result.copy()
            part["ts"] = part["day"].dt.tz_localize("US/Eastern") + pd.Timedelta(hours=h)
            parts.append(part)
        result = pd.concat(parts, ignore_index=True)
    # We deliberately omit half-day decisions and the day before half days,
    # to match the team's target eligibility rule, without reading target Y.
    regular = schedule["market_close"].dt.tz_convert("US/Eastern").dt.hour.eq(16)
    eligible = regular & regular.shift(-1, fill_value=False)
    result = result.loc[result["day"].map(eligible).fillna(False)]
    return result[["ts", "ticker", *FEATURES]].sort_values(["ts", "ticker"]).reset_index(drop=True)

def build_features(start, end, timing, return_kind, market_source):
    warmup = start - pd.Timedelta(days=14)
    # Extra calendar day(s) after end allow us to check the next trading session.
    schedule = mcal.get_calendar("XNYS").schedule(warmup, end + pd.Timedelta(days=14))
    stock = load_returns(warmup, end)
    market = load_market(stock, warmup, end, market_source)
    stock = add_stock_1d(stock, schedule, return_kind)
    print(f"Raw rows after session filters: {len(stock):,}")
    stock["eom"] = stock["day"] - pd.offsets.MonthEnd(1)
    exposures = load_exposures(stock["eom"].unique())
    stock = stock.merge(exposures, on=["ticker", "eom"], how="left", validate="many_to_one")
    print(f"Rows with sector: {stock['sector'].notna().mean():.2%}")
    # Equal-weight return of the available stocks in the same GICS sector.
    stock["sector_1h"] = stock.groupby(["ts", "sector"], sort=False)["stock_1h"].transform("mean")
    stock["relative_sector"] = stock["stock_1h"] - stock["sector_1h"]
    stock = stock.merge(market, on="ts", how="left", validate="many_to_one")
    # beta is a standardized Barra-style exposure, not a raw CAPM beta.
    stock["market_beta"] = stock["market_1h"] * stock["beta_exposure"]
    result = select_decisions(stock, schedule, start, end, timing)
    result[FEATURES] = result[FEATURES].replace([np.inf, -np.inf], np.nan)
    if result.empty or result.duplicated(["ts", "ticker"]).any():
        raise ValueError("Empty or duplicated baseline feature output")
    return result

def align_shock(series, days, name, lag, credit_etf=False):
    """Last available change; never use a same-day or future observation.

    FRED values in percentage points -> change in basis points.
    HYG uses negative adjusted-close percentage return in bp (positive = stress).
    Drop changes spanning more than 7 calendar days, and stale observations.
    """
    s = series.copy()
    if credit_etf:
        if (s.value <= 0).any():
            raise ValueError('HYG adjusted-close prices must be positive')
        s[name] = -10000 * s.value.pct_change(fill_method=None)
    else:
        s[name] = 100 * s.value.diff()
    s.loc[s.obs_day.diff().dt.days.gt(7), name] = np.nan
    cbd = CustomBusinessDay(n=lag, calendar=USFederalHolidayCalendar())
    s['available_day'] = pd.DatetimeIndex([day + cbd for day in s.obs_day])
    # If two source observations map to the same day, keep the newest.
    s = s.sort_values(['available_day', 'obs_day']).drop_duplicates('available_day', keep='last')
    out = pd.merge_asof(pd.DataFrame({'day': pd.DatetimeIndex(days).sort_values().unique()}),
                        s[['available_day', 'obs_day', name]], left_on='day',
                        right_on='available_day', direction='backward')
    stale = (out.day - out.obs_day).dt.days.gt(10)
    out.loc[stale, name] = np.nan
    if not (out.loc[out[name].notna(), 'obs_day'] < out.loc[out[name].notna(), 'day']).all():
        raise ValueError('Macro date alignment failed')
    return out.rename(columns={'obs_day': name + '_obs_day', 'available_day': name + '_available_day'})

def read_series(name):
    path = RAW / f'{name}.csv'
    d = pd.read_csv(path)
    date = next((c for c in d if c.strip().lower() in {'date', 'observation_date', 'timestamp'}), None)
    if date is None or name not in d:
        raise ValueError(f'Expected date and {name} columns in {path}')
    s = pd.Series(pd.to_numeric(d[name], errors='coerce').to_numpy(),
                  index=pd.to_datetime(d[date], errors='raise').dt.normalize(), name=name)
    s = s.dropna().sort_index()
    if s.empty or s.index.has_duplicates:
        raise ValueError(f'Empty or duplicate observations in {path}')
    return s

def residual_ema(lag, schedule, timing):
    """Raven-style historical residual EMA, halflife=4 observed bars.
    Intraday: include the current completed lagged-return bar.
    Preopen: use previous regular-session 16:00 value for all decisions.
    Exclude half-day after-hours bars; therefore not an exact Raven replica.
    """
    z = lag[['ts', 'ticker', 'ret']].copy()
    if z.ts.dt.tz is None or z.duplicated(['ts', 'ticker']).any():
        raise ValueError('Residual returns need unique timezone-aware keys')
    z['ts'] = z.ts.dt.tz_convert('US/Eastern')
    z['day'] = z.ts.dt.tz_localize(None).dt.normalize()
    close = schedule.market_close.dt.tz_convert('US/Eastern').dt.hour
    hours = z.ts.dt.hour
    z = z.loc[hours.between(10, 16) & hours.le(z.day.map(close))].copy()
    z = z.sort_values(['ticker', 'ts']).reset_index(drop=True)
    z['ret'] = z.ret.replace([np.inf, -np.inf], np.nan)
    z[EMA] = z.groupby('ticker', sort=False).ret.transform(lambda s: s.ewm(halflife=4).mean())
    # Do not fabricate a new signal when the current observed return is missing.
    z[EMA] = z[EMA].where(z.ret.notna())
    if timing == 'intraday':
        z = z[z.ts.dt.hour.between(10, 15)].copy()
        group = z.groupby('ts', sort=False)[EMA]
        z[EMA] = ((z[EMA] - group.transform('mean')) / group.transform('std')).clip(-3, 3)
        return z[['ts', 'ticker', EMA]]
    if timing != 'preopen':
        raise ValueError(f'Unknown baseline timing: {timing}')
    z = z[z.ts.dt.hour.eq(16)].copy()
    group = z.groupby('day', sort=False)[EMA]
    z[EMA] = ((z[EMA] - group.transform('mean')) / group.transform('std')).clip(-3, 3)
    days = schedule.index
    z['day'] = z.day.map(pd.Series(days[1:], index=days[:-1]))
    return z[['day', 'ticker', EMA]].dropna(subset=['day'])

def residual_returns(lag, schedule, timing):
    """Past bars only. Reject gaps and half-day windows for the 7-bar sum."""
    z = lag[['ts', 'ticker', 'ret']].copy()
    if z.ts.dt.tz is None:
        raise ValueError('Expected timezone-aware lagged residual returns')
    z['ts'] = z.ts.dt.tz_convert('US/Eastern')
    if z.duplicated(['ts', 'ticker']).any():
        raise ValueError('Duplicate residual return keys')
    if not (z.ts.dt.minute.eq(0) & z.ts.dt.second.eq(0)).all():
        raise ValueError('Expected hourly timestamps on the hour')
    z['day'] = z.ts.dt.tz_localize(None).dt.normalize()
    close = schedule.market_close.dt.tz_convert('US/Eastern').dt.hour
    regular = close.eq(16)
    hours = z.ts.dt.hour
    z = z.loc[hours.between(10, 16) & hours.le(z.day.map(close))].copy()
    z = z.rename(columns={'ret': 'res_1h'})
    z['res_1h'] = z.res_1h.replace([np.inf, -np.inf], np.nan)
    session_id = pd.Series(np.arange(len(schedule)), index=schedule.index)
    z['bar_id'] = z.day.map(session_id) * 7 + z.ts.dt.hour - 10
    z = z.sort_values(['ticker', 'ts']).reset_index(drop=True)
    g = z.groupby('ticker', sort=False)
    contiguous = z.bar_id.sub(g.bar_id.shift(6)).eq(6)
    normal = (z.day.map(regular).fillna(False) &
              z.day.map(regular.shift(1, fill_value=False)).fillna(False))
    total = g.res_1h.rolling(7, min_periods=7).sum().reset_index(level=0, drop=True)
    z['res_1d'] = total.where(contiguous & normal)
    if timing == 'intraday':
        z = z[z.ts.dt.hour.between(10, 15)]
        return z[['ts', 'ticker', 'res_1h', 'res_1d']]
    if timing == 'preopen':
        z = z[z.ts.dt.hour.eq(16)].copy()
        days = schedule.index
        z['day'] = z.day.map(pd.Series(days[1:], index=days[:-1]))
        return z[['day', 'ticker', 'res_1h', 'res_1d']].dropna(subset=['day'])
    raise ValueError(f'Unknown timing: {timing}')


def read_params():
    p = json.loads((HERE / 'params.json').read_text())
    if (p['model'] != 'M4_residual_rates' or float(p['lambda']) != 1.0
            or p['features'] != FINAL_FEATURES or p['fit_intercept']
            or float(p['intercept']) != 0.0
            or pd.Timestamp(p['training_end']) >= pd.Timestamp('2025-01-01')
            or not np.isfinite([p['params'][c] for c in FINAL_FEATURES]).all()):
        raise ValueError('Unexpected frozen parameter specification')
    return p


class RacoonFeatureGen(FeatureGen):
    def __init__(self, start='2025-01-01', end='2025-12-30'):
        super().__init__(MODEL, 'feature1', start, end)
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        if not pd.Timestamp('2025-01-01') <= self.start <= self.end <= pd.Timestamp('2025-12-30'):
            raise ValueError('Only the frozen 2025 test window is supported')

    def _feature(self):
        start, end = self.start, self.end
        config = read_params()['feature_config']
        base, macro = config['baseline_config'], config['macro_config']
        timing = base['timing']
        if timing != 'intraday' or macro['rates_series'] != 'DGS10':
            raise ValueError('Expected the validated intraday DGS10 configuration')
        print('Intraday information timing requires team approval.')
        x = build_features(start, end, timing, base['return_kind'], base['market_source'])
        x = x.loc[np.isfinite(x[FEATURES].to_numpy(dtype=float)).all(axis=1), ['ts','ticker']].copy()
        x['day'] = x.ts.dt.tz_localize(None).dt.normalize()
        lag = pd.read_parquet(DATA_DIR / 'res_lag_returns' / '1h_bar.parquet').reset_index()
        lag['ts'] = lag.ts.dt.tz_convert('US/Eastern')
        lag = lag.loc[lag.ts.dt.date <= end.date()]
        schedule = mcal.get_calendar('XNYS').schedule(lag.ts.min().date(), end + pd.Timedelta(days=7))
        ema = residual_ema(lag, schedule, timing)
        ema = ema.loc[ema.ts.dt.date >= start.date()]
        x = x.merge(ema, on=['ts','ticker'], how='left', validate='one_to_one')
        del ema
        warmup = start - pd.Timedelta(days=30)
        recent = lag.loc[lag.ts.dt.date >= warmup.date()].copy()
        del lag
        recent_schedule = mcal.get_calendar('XNYS').schedule(warmup, end + pd.Timedelta(days=7))
        r = residual_returns(recent, recent_schedule, timing)
        del recent
        x = x.merge(r, on=['ts','ticker'], how='left', validate='one_to_one')
        del r
        s = read_series('DGS10')
        raw = pd.DataFrame({'obs_day':s.index, 'value':s.to_numpy()})
        daily = align_shock(raw, x.day.unique(), 'yield_change_bp', int(macro['release_lag_business_days']))
        change = s.diff()*100
        change.loc[change.index.to_series().diff().dt.days.gt(7)] = np.nan
        daily['yield_vol_bp'] = daily.yield_change_bp_obs_day.map(change.rolling(20,min_periods=20).std()).where(daily.yield_change_bp.notna())
        x = x.merge(daily[['day','yield_change_bp','yield_vol_bp']], on='day', how='left', validate='many_to_one')
        x['ema_x_yield_change'] = x.res_ema4*x.yield_change_bp
        x['ema_x_yield_vol'] = x.res_ema4*x.yield_vol_bp
        x = x.loc[np.isfinite(x[FINAL_FEATURES].to_numpy(dtype=float)).all(axis=1), ['ts','ticker',*FINAL_FEATURES]]
        if x.empty or x.duplicated(['ts','ticker']).any():
            raise ValueError('Empty or duplicate feature output')
        print('Final feature rows:', len(x))
        return x.sort_values(['ts','ticker']).set_index('ts')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', default='2025-01-01')
    p.add_argument('--end', default='2025-12-30')
    args = p.parse_args()
    RacoonFeatureGen(args.start,args.end).gen()
