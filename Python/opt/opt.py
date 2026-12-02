import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Python/, so `riskmodel` imports when run as a script
from riskmodel.risk import RiskModel

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FORECAST_DIR = DATA_DIR / "forecasts"  # <model_name>/forecast.parquet
SPREAD_COST_PATH = DATA_DIR / "spread" / "1h_bar.parquet"
BAR_DIR = DATA_DIR / "XNAS.ITCH"  # <date>/all.parquet: hourly bars with adjust_factor and split_factor
OUTPUT_DIR = DATA_DIR / "simulation"
DECISION_HOURS = range(10, 16)
TZ = "US/Eastern"
POSITION_UNIT = 1e6        # optimizer positions are in $M: Clarabel fails on the problem in raw dollars


@dataclass
class PortfolioSetting:
    initial_capital: float = 1e8
    risk_aversion: float = 5.7e-7
    spread_cost_aversion: float = 1            # weight on the one-way spread cost; 2 prices the round trip against a 1-day alpha
    max_gross: float = 2e8                      # limit on the gross dollar book, sum of |positions|
    lot_size: int = 100                         # trades are rounded to multiples of lot_size shares


class Simulator:
    """Hourly back-test of the Grinold-Kahn portfolio construction objective (APM ch. 14, eq. 14-10):
    at each decision hour pick dollar holdings h maximizing  f'h - lambda * h' Sigma h - spread_cost_aversion * a'|h - h0|,
    alpha minus active risk penalty minus transaction cost, subject to sum|h| <= max_gross. f is the 1-day forecast,
    Sigma = L F L' + D^2 the factor risk model, a = half spread / price (so a'|h - h0| = half spread * shares traded)
    and h0 the current holdings. Holdings are whole shares marked at the bar close; trades are rounded to lots of lot_size shares
    and paid from cash, along with their spread cost. Splits scale the shares and dividends are paid to cash."""

    def __init__(self, model_name, begin, end, portfolio_setting=None):
        self.model_name = model_name
        self.portfolio_setting = portfolio_setting or PortfolioSetting()
        self.trading_days = self._get_trading_days(begin, end)
        self.forecast = pd.read_parquet(FORECAST_DIR / model_name / "forecast.parquet").sort_index()
        self.spread_cost = pd.read_parquet(SPREAD_COST_PATH).set_index("ts").sort_index()

        self.shares = pd.Series(dtype=float)  # whole shares held per ticker
        self.last_bar = pd.DataFrame(columns=["close", "split_factor", "adjust_factor"], dtype=float)  # per ticker at its last mark
        self.cash = self.portfolio_setting.initial_capital
        self.nav = self.portfolio_setting.initial_capital   # NAV at the previous close
        self.positions, self.trades, self.hours, self.daily = [], [], [], []

    def _get_trading_days(self, begin, end):
        nyse = mcal.get_calendar("XNYS")
        schedule = nyse.schedule(begin, end)
        return schedule.drop(nyse.early_closes(schedule).index).index.date  # skip half days

    def _holdings(self):
        """Dollar value per held ticker: shares * close at its last mark."""
        return self.shares * self.last_bar["close"].reindex(self.shares.index)

    def run(self):
        for for_date in self.trading_days:
            print(f"Start simulating : {for_date}")
            self.optimize(for_date)
            self.eod(for_date)
        self.save()
        daily = pd.DataFrame(self.daily)
        print(f"Final NAV {daily['nav'].iloc[-1]:,.0f}, gross pnl {daily['gross_pnl'].sum():,.0f}, net pnl {daily['net_pnl'].sum():,.0f}, "
              f"spread cost {daily['spread_cost'].sum():,.0f}, Sharpe {daily['sharpe'].iloc[-1]:.2f}")


    def optimize(self, for_date):
        """Trade at each decision hour, then hold the 15:00 book to the 16:00 close.
        Records post-trade positions (ts, ticker, shares, price, dollar_position) and trades
        (ts, ticker, shares, trade = shares * close, mid, spread_cost)."""
        s = self.portfolio_setting
        # variance over the forecast horizon = 1-day variance * horizon in days, folded into the risk aversion
        risk_aversion = s.risk_aversion
        bars = pd.read_parquet(BAR_DIR / str(for_date) / "all.parquet").sort_index()
        bar_times = bars.index.unique()
        risk = RiskModel(for_date)
        factor_cov = risk.get_factor_cov()
        loading = risk.get_factor_loading()[factor_cov.columns]
        specific_vol = risk.get_specific_risk()
        factor_chol = np.linalg.cholesky(factor_cov.to_numpy())  # F = G G', so y' F y = |G' y|^2

        def mark(ts):
            """Move held tickers to their bar at ts and apply corporate actions since their last mark. From
            databento_adapter, split_factor = cumulative split ratio and adjust_factor = cumulative
            split ratio / (1 - dividend / prev_close), so between two marks dividend / prev_close = 1 - split * A_prev / A_now.
            Shares are scaled by the split ratio, with the fractional share paid in cash at the close, and the dividend
            (dividend / prev_close * close at the last mark per pre-split share) is paid to cash. A ticker with no bar
            at ts keeps its last bar."""
            bar = bars.loc[[ts]].set_index("ticker")[["close", "split_factor", "adjust_factor"]]
            prev, now = self.last_bar.reindex(self.shares.index), bar.reindex(self.shares.index)
            split = (now["split_factor"] / prev["split_factor"]).fillna(1.0)
            dividend_yield = (1 - split * prev["adjust_factor"] / now["adjust_factor"]).fillna(0.0)
            self.cash += (self.shares * dividend_yield * prev["close"]).sum()
            split_shares = (self.shares * split).round(6)  # round(6) drops float error in the split ratio
            self.cash += ((split_shares - np.trunc(split_shares)) * now["close"]).fillna(0.0).sum()
            self.shares = np.trunc(split_shares)
            self.last_bar = bar.combine_first(self.last_bar)

        def post_optimize(ts, target, price, half_spread, mid):
            """Round the trades to the optimal dollar targets to lots of lot_size shares and trade at the ts close,
            paying the trades and their spread cost (half spread * |shares|) from cash. Held tickers outside the universe
            are closed in full (odd lot included), at their last close when they have no bar at ts. Records the trades and post-trade positions
            and returns the hour's spread cost and turnover (sum|trade| / 2)."""
            target = target.reindex(self.shares.index.union(target.index)).fillna(0.0)
            price = price.combine_first(self.last_bar["close"].reindex(self.shares.index))
            current = self.shares.reindex(target.index).fillna(0.0)
            shares = ((target / price - current) / s.lot_size).round() * s.lot_size
            shares = shares.where(target != 0, -current).fillna(0.0)  # target 0: ticker left the universe, close it
            shares = shares[shares != 0]
            trade = shares * price[shares.index]
            spread_cost = half_spread.reindex(shares.index).fillna(0.0) * shares.abs()
            self.cash -= trade.sum() + spread_cost.sum()
            self.shares = self.shares.add(shares, fill_value=0.0)
            self.shares = self.shares[self.shares != 0]

            self.trades.append(pd.DataFrame(dict(ts=ts, ticker=shares.index, shares=shares, trade=trade,
                                                 mid=mid.reindex(shares.index), spread_cost=spread_cost)))
            held_price = self.last_bar["close"].reindex(self.shares.index)
            self.positions.append(pd.DataFrame(dict(ts=ts, ticker=self.shares.index, shares=self.shares, price=held_price,
                                                    dollar_position=self.shares * held_price)))
            return spread_cost.sum(), trade.abs().sum() / 2

        for ts in bar_times[bar_times.hour.isin(DECISION_HOURS)]:
            mark(ts)
            # crossed quotes (bid > ask) have no half spread: NaN costs make the objective non-DCP
            quote = self.spread_cost.loc[[ts]].set_index("ticker").dropna(subset=["half_spread"])
            half_spread, mid = quote["half_spread"], (quote["bid"] + quote["ask"]) / 2
            price = bars.loc[[ts]].set_index("ticker")["close"].dropna()
            universe = (loading.index.intersection(specific_vol.index).intersection(half_spread.index)
                        .intersection(price.index))
            forecast = (self.forecast.loc[[ts]].set_index("symbol")["forecast"] if ts in self.forecast.index
                        else pd.Series(dtype=float)).reindex(universe).fillna(0.0)  # no forecast at ts: no alpha

            # spread cost = half spread * shares traded, shares traded = |h - position| / price
            position = self._holdings().reindex(universe).fillna(0.0).to_numpy() / POSITION_UNIT
            cost_per_dollar = (half_spread[universe] / price[universe]).to_numpy()
            h = cp.Variable(len(universe))  # dollar positions in $M
            variance = (cp.sum_squares(factor_chol.T @ loading.loc[universe].to_numpy().T @ h)
                        + cp.sum_squares(cp.multiply(specific_vol[universe].to_numpy(), h)))
            objective = (forecast.to_numpy() @ h - risk_aversion * POSITION_UNIT * variance
                         - s.spread_cost_aversion * cost_per_dollar @ cp.abs(h - position))
            problem = cp.Problem(cp.Maximize(objective), [cp.norm1(h) <= s.max_gross / POSITION_UNIT])
            problem.solve(solver=cp.CLARABEL)
            if h.value is None or problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                print(f"  solver {problem.status} at {ts}: keeping current holdings")
                h.value = position  # no trade in the universe this hour

            spread_cost, turnover = post_optimize(ts, pd.Series(h.value * POSITION_UNIT, index=universe), price,
                                                  half_spread, mid)
            self.hours.append(dict(spread_cost=spread_cost, turnover=turnover, risk=POSITION_UNIT * np.sqrt(variance.value)))
        mark(bar_times[bar_times.hour == 16][0])

    def eod(self, for_date):
        """Daily NAV, gross_pnl (before spread cost), net_pnl (= gross_pnl - spread_cost), spread cost, turnover (sum|trade| / 2), turnover_ratio (turnover / gross), gross, net, mean predicted 1-day
        dollar risk of the hourly books and the running annualized Sharpe of daily returns."""
        holdings = self._holdings()
        nav = self.cash + holdings.sum()
        hours = pd.DataFrame(self.hours)
        ret = (nav - self.nav) / self.nav
        returns = np.array([d["ret"] for d in self.daily] + [ret])
        sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(252) if len(returns) > 1 else np.nan
        gross = holdings.abs().sum()
        spread_cost = hours["spread_cost"].sum()
        self.daily.append(dict(date=for_date, nav=nav, gross_pnl=nav - self.nav + spread_cost, net_pnl=nav - self.nav, ret=ret,
                               spread_cost=spread_cost,
                               turnover=hours["turnover"].sum(), turnover_ratio=hours["turnover"].sum() / gross,
                               gross=gross, net=holdings.sum(), risk=hours["risk"].mean(), sharpe=sharpe))
        self.nav = nav
        self.hours = []

    def save(self):
        """positions.parquet and trades.parquet: one row per decision hour and ticker. daily.parquet: one row per day.
        pnl.png: see pnl_plot."""
        out_dir = OUTPUT_DIR / f"{self.model_name}-{datetime.now():%Y%m%d-%H%M%S}"
        out_dir.mkdir(parents=True)
        pd.concat(self.positions, ignore_index=True).to_parquet(out_dir / "positions.parquet", index=False)
        pd.concat(self.trades, ignore_index=True).to_parquet(out_dir / "trades.parquet", index=False)
        daily = pd.DataFrame(self.daily).set_index("date")
        daily.to_parquet(out_dir / "daily.parquet")
        self.pnl_plot(daily, out_dir / "pnl.png")

    def pnl_plot(self, daily, path):
        """Cumulative gross and net P&L, and drawdown of NAV from its running peak, saved to path."""
        dates = pd.to_datetime(daily.index)
        net = daily["net_pnl"].cumsum() / 1e6
        gross = daily["gross_pnl"].cumsum() / 1e6
        nav = pd.concat([pd.Series([self.portfolio_setting.initial_capital]), daily["nav"].reset_index(drop=True)])
        drawdown = (nav / nav.cummax() - 1).iloc[1:].to_numpy() * 100
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, height_ratios=[3, 1])
        for series, label, color in [(gross, "gross", "#f47230"), (net, "net", "#257de0")]:
            top.plot(dates, series, lw=2, color=color, label=label)
            top.annotate(f"{label} {series.iloc[-1]:+.2f}M", (dates[-1], series.iloc[-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=9, color="#191919")
        top.axhline(0, color="#666666", lw=0.8)
        top.set_ylabel("cumulative P&L ($M)")
        top.set_title(f"{self.model_name}: net P&L {net.iloc[-1]:+.2f}M, spread cost {daily['spread_cost'].sum() / 1e6:.2f}M, "
                      f"Sharpe {daily['sharpe'].iloc[-1]:.2f}, max drawdown {drawdown.min():.2f}%", loc="left", fontsize=11)
        top.legend(loc="upper left", frameon=False)
        bottom.plot(dates, drawdown, lw=2, color="#257de0")
        bottom.set_ylabel("drawdown (%)")
        for axis in (top, bottom):
            axis.grid(color="#e6e6e6", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    simulator = Simulator('chihuahuan_raven', '2024-01-01', '2024-07-01')  # development period (2025 is the test period)
    simulator.run()
