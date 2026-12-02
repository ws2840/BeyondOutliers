"""
Common Raven features of stock i at decision time t (10:00..15:00), from data known at t only, in daily return units:
- rev_spr: spread-gated residual reversal.
    e_{i,t} = EMA of the stock's hourly residual returns (data/res_lag_returns) over its bars, half-life 7 hours
    s_{i,t} = sign(e) log(1 + |e| / (2 median_i |e|)), signed log: the raw EMA is fat-tailed (cross-sectional excess
              kurtosis 11), s is close to normal (excess kurtosis 0.06)
    q_{i,t} = cross-sectional rank in [0, 1] of the stock's relative half-spread (half-spread / mid at the decision
              minutes, data/spread/1h_bar.parquet), EMA half-life 30 decision samples (5 days)
    rev_spr = Z(Z(s) * q) * median_i(specific vol of the day)
  The reversal of residual returns is a liquidity-provision effect: it is ~0 for the tightest-spread third of stocks
  and strong elsewhere, hence the gate q.
- sue_a: earnings surprise vs analyst consensus (post-earnings-announcement drift), from WRDS I/B/E/S
  (data/fundamentals, Python/market_data/fundamental_download.py).
    u = (actual quarterly EPS - consensus) / (|consensus| + 0.10), consensus = median of each analyst's last estimate
        of that quarter in the 90 days before the announcement; held from the trading day after the announcement
        until the next one
    sue_a = Z(sign(u) log(1 + |u| / median_i |u|)) * median_i(specific vol of the day)
Z() is the cross-sectional z-score at t clipped at +-3 (missing -> 0). The median specific vol (data/specific_risk,
known at the start of the day) gives the forecast its time-varying scale, alpha = vol * IC * score (Grinold-Kahn
Ch. 10-11), without changing the cross-sectional ranking.
Selection (train period only, 65 candidates, each made close to normal without the target: log of positive signals,
signed log of fat-tailed signed ones):
  market: residual / factor / overnight / intraday return EMAs (half-lives 1 h..20 days), spread-gated reversals,
    residual vol, range, dollar / relative / signed volume, volume-weighted reversal, vol-standardized shocks,
    correlation-peer gap, close location in the bar, 5-day max / min / drawdown of residual returns, idiosyncratic
    skewness, top-of-book order book at the decision minute (quote size and order-count imbalance and its change,
    depth / volume, order size, spread in ticks, aggressor side, trade and bar close vs mid, bid-ask bounce);
  fundamental (WRDS Compustat quarterly and I/B/E/S, effective the trading day after the report): standardized
    unexpected earnings (seasonal random walk and vs analyst consensus, held or decayed with 10 / 40 day half-lives),
    earnings-announcement residual return, analyst revision flow and breadth EMAs (5 / 20 days), expected
    announcement in the target window, gross / operating profitability, ROE, accruals, asset and sales growth,
    share issuance, R&D intensity.
  Multiple linear regression weighted by residual risk (1 / specific variance), y winsorized at +-5 specific vols;
  forward selection on the joint model with Fama-MacBeth t-stats (cross-sectional WLS per decision time, averaged by
  day, Newey-West 5 lags), Bonferroni 95% family-wise over the 65 candidates (|t| > 3.36). Entered: the spread-gated
  reversal (joint t -4.1) and sue_a (joint t 3.8); the next best had t -3.3.
Saved to data/forecasts/common_raven/feature1.parquet (index ts, columns ticker, rev_spr, sue_a).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.feature_gen_api import DATA_DIR, FeatureGen

RES_HALF_LIFE = 7  # hours (bars)
SPREAD_HALF_LIFE = 30  # decision samples, 6 per day
CONSENSUS_WINDOW = pd.Timedelta(days=90)
FEATURES = ["rev_spr", "sue_a"]


class CommonRavenFeatureGen(FeatureGen):
    def __init__(self, start, end):
        super().__init__("common_raven", "feature1", start, end)

    def _feature(self):
        def zscore(x, ts):
            by = x.groupby(ts)
            return ((x - by.transform("mean")) / by.transform("std")).clip(-3, 3).fillna(0.0)

        def analyst_surprise():
            """Quarterly EPS surprise vs analyst consensus per (I/B/E/S ticker, effective trading day)."""
            fund = DATA_DIR / "fundamentals"
            actual = pd.read_parquet(fund / "ibes_actuals.parquet").dropna(subset=["value"]).astype({"value": float})
            actual = actual.sort_values("anndats").drop_duplicates(["ibes_ticker", "pends"], keep="last")
            est = pd.read_parquet(fund / "ibes_detail.parquet").dropna(subset=["value"]).astype({"value": float})
            est = est[est["fpi"] == "6"].merge(actual[["ibes_ticker", "pends", "anndats"]].rename(
                columns={"pends": "fpedats", "anndats": "ann"}), on=["ibes_ticker", "fpedats"])
            est = est[(est["anndats"] < est["ann"]) & (est["anndats"] >= est["ann"] - CONSENSUS_WINDOW)]
            consensus = (est.sort_values("anndats").drop_duplicates(["ibes_ticker", "fpedats", "analys"], keep="last")
                         .groupby(["ibes_ticker", "fpedats"])["value"].median().rename("consensus"))
            actual = actual.join(consensus, on=["ibes_ticker", "pends"])
            actual["u"] = (actual["value"] - actual["consensus"]) / (actual["consensus"].abs() + 0.10)
            days = pd.DatetimeIndex(self._trading_days).astype("datetime64[ns]")
            after = days.searchsorted(actual["anndats"], side="right")  # first trading day after the announcement
            actual = actual[after < len(days)].assign(eff=days[after[after < len(days)]])
            return actual.dropna(subset=["u"])[["ibes_ticker", "eff", "u"]].sort_values("eff")

        res = pd.read_parquet(DATA_DIR / "res_lag_returns" / "1h_bar.parquet").reset_index()
        res = res.sort_values(["ticker", "ts"], ignore_index=True)
        res["e"] = res.groupby("ticker")["ret"].ewm(halflife=RES_HALF_LIFE).mean().reset_index(level=0, drop=True)

        spread = pd.read_parquet(DATA_DIR / "spread" / "1h_bar.parquet").sort_values(["ticker", "ts"], ignore_index=True)
        rel = (spread["half_spread"] / ((spread["bid"] + spread["ask"]) / 2)).where(spread["half_spread"] > 0)
        spread["spr"] = rel.groupby(spread["ticker"]).ewm(halflife=SPREAD_HALF_LIFE).mean().reset_index(level=0, drop=True)

        f = res[["ts", "ticker", "e"]].merge(spread[["ts", "ticker", "spr"]], on=["ts", "ticker"], how="left")
        f = f[f["ts"].dt.date.isin(self._trading_days) & f["ts"].dt.hour.between(10, 15)].reset_index(drop=True)
        f["spr"] = zscore(f["spr"], f["ts"])
        signed_log = np.sign(f["e"]) * np.log1p(f["e"].abs() / (2 * f["e"].abs().groupby(f["ts"]).transform("median")))
        gated = zscore(signed_log, f["ts"]) * f.groupby("ts")["spr"].rank(pct=True)
        f["rev_spr"] = zscore(gated, f["ts"])

        link = pd.read_parquet(DATA_DIR / "fundamentals" / "link.parquet").dropna(subset=["ibes_ticker"])
        link = link.sort_values("sdate").drop_duplicates("ticker", keep="last").set_index("ticker")["ibes_ticker"]
        f["ibes_ticker"] = f["ticker"].map(link).fillna("")
        f["date"] = f["ts"].dt.tz_localize(None).dt.normalize()
        f = pd.merge_asof(f.sort_values("date"), analyst_surprise(), left_on="date", right_on="eff", by="ibes_ticker")
        f["sue_a"] = zscore(np.sign(f["u"]) * np.log1p(f["u"].abs() / f["u"].abs().where(f["u"] != 0)
                                                       .groupby(f["ts"]).transform("median")), f["ts"])

        median_vol = {pd.Timestamp(p.stem).date(): pd.read_parquet(p)["specific_vol"].median()
                      for p in (DATA_DIR / "specific_risk").glob("*.parquet")}
        f[FEATURES] = f[FEATURES].mul(f["ts"].dt.date.map(median_vol), axis=0)
        f = f.dropna(subset=FEATURES)
        return f[["ts", "ticker", *FEATURES]].set_index("ts").sort_index(kind="stable")


if __name__ == "__main__":
    CommonRavenFeatureGen("2018-05-01", "2025-12-31").gen()
