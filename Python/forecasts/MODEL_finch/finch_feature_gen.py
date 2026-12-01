"""
Finch features of stock i at decision time t (10:00..15:00): five independent signals of the 1-day forward residual
return, each z-scored across stocks at t, clipped at +-3, missing = 0 (combination.components):

- mid_anchor: five-day sector-relative quote-midpoint deviation, a reversal (microstructure_features.py).
- rank_pressure: hourly price pressure from past residuals, sector prices and a VWAP proxy, ridge pooled over hours
  (price_pressure/).
- path: the last 35 hourly bars of OHLCV and residual path through fixed random 3-bar convolutions + ridge
  (price_path/).
- book: persistent displayed order-book pressure, bid versus ask size (microstructure_orderbook.py).
- quality: sector-relative JKP fundamental quality, lagged two months (fundamental.py).

The fitted members (rank_pressure, path) are refit once a year on labels realized before that year starts.
The current decision's features use only information available at that decision. Build the member caches with
`five_signals.py all --cache DIR`. The member generators include 2025.
Saved as data/forecasts/finch/feature1.parquet, indexed by ts with a ticker column; load_features() reads it.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Python/, so `forecasts` imports when run as a script
from forecasts.feature_gen_api import FORECAST_OUT_DIR, FeatureGen
from forecasts.MODEL_finch.combination import FEATURES, components


class FinchFeatureGen(FeatureGen):
    def __init__(self, start, end, cache):
        super().__init__("finch", "feature1", start, end)
        self._cache = Path(cache).expanduser()
        self._years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)

    def _feature(self):
        sessions = pd.DatetimeIndex(self._trading_days)
        frames = []
        for year in self._years:
            scores = components(year, cache=self._cache)
            days = scores.ts.dt.tz_localize(None).dt.normalize()
            frames.append(scores.loc[days.isin(sessions)])
        return pd.concat(frames, ignore_index=True).set_index("ts").sort_index()


def load_features(filters=None):
    """Finch features, indexed by ts with a ticker column."""
    return pd.read_parquet(FORECAST_OUT_DIR / "finch" / "feature1.parquet", filters=filters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="scratch directory of five_signals.py all")
    args = parser.parse_args()
    FinchFeatureGen("2020-01-01", "2025-12-30", args.cache).gen()
