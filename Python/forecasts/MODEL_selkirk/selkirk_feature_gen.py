"""
Selkirk features of stock i at decision time t (10:00..15:00). Built to complement Chihuahuan Raven (short-term
reversal of hourly residual returns): every feature has near-zero cross-sectional correlation with Raven's
res_1h_ema4h, so the two forecasts can be added in the ensemble. Two groups:

Intraday liquidity and volatility (hourly, from bars with label <= t):
- abn_vol: log of the stock's volume over its last 7 bars (1 trading day) over its average daily volume of the last
  20 days (data/XNAS.ITCH). High recent volume predicts a higher residual return (high-volume return premium).
- spread_shock: minus log of the stock's relative half spread over its last 7 bars over its 20-day average
  (data/spread/1h_bar.parquet). A spread that has just widened predicts a lower residual return.
- ivol_20d: minus the standard deviation of the stock's hourly residual returns over the last 20 days, scaled to 1 day
  (data/res_lag_returns). Low idiosyncratic volatility predicts a higher residual return.
- resmom_12_1: the stock's residual return from 12 months to 1 month ago over its residual volatility (residual
  momentum, Blitz, Huij and Martens 2011).
- clv_orth: minus the close location value over the last day, (close - low) / (high - low) - 0.5, orthogonalized
  across stocks to the 4-hour residual EMA (Raven's feature, recomputed here), so it keeps only the part of
  "closing near the day's high/low" that is not plain reversal.

Monthly characteristics (JKP, data/beta/<previous month-end>.parquet, known before any bar of the month):
- ivol_ff3_21d (low risk), qmj, qmj_growth (quality), ebit_bev, ni_be (profitability), prc_highprc_252d (52-week
  high), each multiplied by its JKP direction so that higher = the leg JKP expects to earn more.

Each feature is z-scored across stocks at each decision time and clipped at +-3 (twice); missing values are set to 0.
Feature choice and signs use the train period only (selkirk_fit.py). Saved in three files, since one would exceed
GitHub's 100 MB file limit (FEATURE_FILES): data/forecasts/selkirk/feature1.parquet (liquidity), feature2.parquet
(volatility and trend) and feature3.parquet (monthly JKP), each indexed by ts with a ticker column; load_features()
joins them.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.feature_gen_api import DATA_DIR, FORECAST_OUT_DIR, FeatureGen

BARS = 7                                    # hourly bars per trading day, labels 10:00..16:00
INTRADAY = ["abn_vol", "spread_shock", "ivol_20d", "resmom_12_1", "clv_orth"]
JKP_DIRECTION = {"ivol_ff3_21d": -1, "qmj": 1, "qmj_growth": 1, "ebit_bev": 1, "ni_be": 1, "prc_highprc_252d": 1}
FEATURES = INTRADAY + list(JKP_DIRECTION)
FEATURE_FILES = {"feature1": ["abn_vol", "spread_shock", "clv_orth"], "feature2": ["ivol_20d", "resmom_12_1"],
                 "feature3": list(JKP_DIRECTION)}


def _wide(df, col):
    df = df.reset_index()
    return df.pivot_table(index="ts", columns="ticker", values=col, aggfunc="last").sort_index()


def _zscore(x):
    """Cross-sectional z-score per row, clipped at +-3, twice (so a few outliers do not shrink everyone else)."""
    x = x.astype("float64").replace([np.inf, -np.inf], np.nan)
    for _ in range(2):
        x = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0).clip(-3, 3)
    return x


class SelkirkFeatureGen(FeatureGen):
    def __init__(self, start, end):
        super().__init__("selkirk", "feature1", start, end)

    def _intraday(self):
        res = _wide(pd.read_parquet(DATA_DIR / "res_lag_returns" / "1h_bar.parquet"), "ret")
        bars = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(DATA_DIR / "XNAS.ITCH" / "*" / "all.parquet"))))
        bars.index.name = "ts"
        grid = dict(index=res.index, columns=res.columns)
        volume, high = _wide(bars, "volume").reindex(**grid), _wide(bars, "high").reindex(**grid)
        low, close = _wide(bars, "low").reindex(**grid), _wide(bars, "close").reindex(**grid)
        spread = pd.read_parquet(DATA_DIR / "spread" / "1h_bar.parquet")
        spread = spread.assign(rel=spread["half_spread"] / ((spread["bid"] + spread["ask"]) / 2)).set_index("ts")
        rel_spread = _wide(spread, "rel").reindex(**grid)

        def roll_sum(x, n, lag=0):
            return x.shift(lag).rolling(n, min_periods=int(0.7 * n)).sum()

        f = {}
        day_volume = volume.rolling(BARS, min_periods=5).sum()
        f["abn_vol"] = np.log((day_volume + 1) / (volume.rolling(20 * BARS, min_periods=10 * BARS).sum() / 20 + 1))
        f["spread_shock"] = -np.log(rel_spread.rolling(BARS, min_periods=3).mean()
                                    / rel_spread.rolling(20 * BARS, min_periods=10 * BARS).mean())
        f["ivol_20d"] = -res.rolling(20 * BARS, min_periods=10 * BARS).std() * np.sqrt(BARS)
        f["resmom_12_1"] = (roll_sum(res, 231 * BARS, lag=21 * BARS)
                            / (res.rolling(252 * BARS, min_periods=120 * BARS).std() * np.sqrt(231 * BARS)))
        day_high, day_low = high.rolling(BARS, min_periods=5).max(), low.rolling(BARS, min_periods=5).min()
        clv = _zscore(-((close - day_low) / (day_high - day_low) - 0.5))
        ema4h = _zscore(res.ewm(halflife=4).mean())                        # Raven's feature, recomputed
        beta = (clv * ema4h).sum(axis=1) / (ema4h * ema4h).sum(axis=1)
        f["clv_orth"] = clv - ema4h.mul(beta, axis=0)
        return {k: _zscore(v) for k, v in f.items()}

    def _monthly(self, index, columns):
        """JKP characteristics of the previous month-end, broadcast to the bars of the month."""
        frames = []
        for path in sorted(glob.glob(str(DATA_DIR / "beta" / "*.parquet"))):
            b = pd.read_parquet(path, columns=["ticker", *JKP_DIRECTION])
            frames.append(b.assign(eom=pd.Timestamp(Path(path).stem)))
        chars = pd.concat(frames)
        bar_eom = pd.Series(index.tz_localize(None).normalize() - pd.offsets.MonthEnd(1), index=index)  # strictly before
        out = {}
        for name, sign in JKP_DIRECTION.items():
            panel = chars.pivot_table(index="eom", columns="ticker", values=name, aggfunc="last") * sign
            panel = panel.reindex(columns=columns).reindex(bar_eom.values)
            panel.index = index
            out[name] = _zscore(panel)
        return out

    def _feature(self):
        f = self._intraday()
        any_feature = next(iter(f.values()))
        f.update(self._monthly(any_feature.index, any_feature.columns))
        long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
        long.index.names = ["ts", "ticker"]
        long = long.reset_index()
        long = long[long["ts"].dt.date.isin(self._trading_days) & long["ts"].dt.hour.between(10, 15)]
        res = pd.read_parquet(DATA_DIR / "res_lag_returns" / "1h_bar.parquet").reset_index()[["ts", "ticker"]]
        long = long.merge(res, on=["ts", "ticker"])                       # stocks with a return at t only
        long[FEATURES] = long[FEATURES].fillna(0.0).astype("float32")
        return long[["ts", "ticker", *FEATURES]].set_index("ts").sort_index(kind="stable")

    def gen(self):
        """Like FeatureGen.gen, but split into FEATURE_FILES, zstd-compressed."""
        feature_df = self._feature()
        out_dir = FORECAST_OUT_DIR / self._model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, columns in FEATURE_FILES.items():
            feature_df[["ticker", *columns]].to_parquet(out_dir / f"{name}.parquet", compression="zstd")


def load_features():
    """All feature files joined on (ts, ticker): index ts, columns ticker and FEATURES."""
    out_dir = FORECAST_OUT_DIR / "selkirk"
    parts = [pd.read_parquet(out_dir / f"{name}.parquet").reset_index() for name in FEATURE_FILES]
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=["ts", "ticker"])
    return out.set_index("ts")[["ticker", *FEATURES]]


if __name__ == "__main__":
    SelkirkFeatureGen("2018-05-01", "2025-12-31").gen()
