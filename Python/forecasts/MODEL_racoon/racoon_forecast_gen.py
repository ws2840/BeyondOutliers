"""Generate the team-format forecast from frozen M4 parameters."""
import argparse
import numpy as np
import pandas as pd
from forecasts.forecast_gen_api import ForecastModel, DATA_DIR
from .racoon_feature_gen import MODEL, FINAL_FEATURES, read_params


class RacoonForecastModel(ForecastModel):
    def __init__(self, start='2025-01-01', end='2025-12-30'):
        if not pd.Timestamp('2025-01-01') <= pd.Timestamp(start) <= pd.Timestamp(end) <= pd.Timestamp('2025-12-30'):
            raise ValueError('Only the frozen 2025 test window is supported')
        super().__init__(MODEL,start,end)
        self.params = read_params()
        self.features = pd.read_parquet(DATA_DIR / 'forecasts' / MODEL / 'feature1.parquet').sort_index()
        if self.features.index.tz is None:
            raise ValueError('Expected timezone-aware features')
        self.features.index = self.features.index.tz_convert('US/Eastern')
        self.beta = np.array([self.params['params'][c] for c in FINAL_FEATURES])
        self.days = self.features.index.date

    def _forecast(self, for_date):
        today = self.features.loc[self.days == for_date]
        out = today[['ticker']].rename(columns={'ticker':'symbol'}).copy()
        out['forecast'] = today[FINAL_FEATURES].to_numpy(dtype=float) @ self.beta
        return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',default='2025-01-01')
    p.add_argument('--end',default='2025-12-30')
    args = p.parse_args()
    RacoonForecastModel(args.start,args.end).gen()
