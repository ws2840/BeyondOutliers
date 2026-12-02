"""Annual walk-forward calibration of Falcon's prior-day UMR signal.

For forecast year Y, fit a no-intercept OLS slope on the hourly target from
calendar year Y-1, omitting its final five NYSE trading sessions. The fitted
slope is frozen for every prediction in Y. No 2020 forecasts are generated.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

sys.path.append(str(Path(__file__).resolve().parents[2]))
from forecasts.forecast_gen_api import DATA_DIR, ForecastModel

FEATURE_PATH = DATA_DIR / "forecasts" / "falcon" / "feature1.parquet"
TARGET_PATH = DATA_DIR / "target" / "1h_bar.parquet"
EXCLUDE_LAST_SESSIONS = 5


class FalconForecastModel(ForecastModel):
    def __init__(self, start="2021-01-01", end="2025-12-30", signal="umr",
                 feature_path=FEATURE_PATH, target_path=TARGET_PATH):
        super().__init__("falcon", start, end)
        if not len(self._trading_days):
            raise ValueError("The forecast date range contains no NYSE sessions")
        years = sorted({day.year for day in self._trading_days})
        if years[0] < 2021:
            raise ValueError("Falcon does not issue forecasts before 2021")
        if signal not in {"umr", "umr_raw", "umr_raw_z"}:
            raise ValueError("signal must be umr, umr_raw or umr_raw_z")

        self.signal = signal
        self.feature_path = Path(feature_path)
        self.target_path = Path(target_path)
        if not self.feature_path.exists():
            raise FileNotFoundError(
                f"{self.feature_path} is missing; run falcon_feature_gen.py first")
        self.features = pd.read_parquet(self.feature_path, columns=["ticker", signal]).sort_index()
        self.features.index = pd.DatetimeIndex(self.features.index)
        if self.features.index.tz is None:
            raise ValueError("Falcon feature timestamps must have a timezone")
        self.coefficients = {year: self._fit_previous_year(year) for year in years}

    def _fit_previous_year(self, forecast_year: int) -> float:
        training_year = forecast_year - 1
        sessions = mcal.get_calendar("XNYS").valid_days(
            f"{training_year}-01-01", f"{training_year}-12-31").date
        if len(sessions) <= EXCLUDE_LAST_SESSIONS:
            raise ValueError(f"Not enough trading days in {training_year}")
        cutoff = sessions[-EXCLUDE_LAST_SESSIONS]

        x = self.features[
            (self.features.index.year == training_year)
            & (self.features.index.date < cutoff)
        ].reset_index()
        if x.empty:
            raise ValueError(f"No Falcon features available to fit {forecast_year}")

        lower = pd.Timestamp(f"{training_year}-01-01", tz="US/Eastern")
        upper = pd.Timestamp(cutoff, tz="US/Eastern")
        y = pd.read_parquet(
            self.target_path,
            columns=["ticker", "ret"],
            filters=[("ts", ">=", lower), ("ts", "<", upper)],
        ).reset_index()
        training = x.merge(y, on=["ts", "ticker"], how="inner", validate="one_to_one")
        signal = training[self.signal].to_numpy(dtype=float)
        target = training["ret"].to_numpy(dtype=float)
        valid = np.isfinite(signal) & np.isfinite(target)
        signal, target = signal[valid], target[valid]
        denominator = np.dot(signal, signal)
        if not len(signal) or not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"No usable feature/target pairs to fit {forecast_year}")
        return float(np.dot(signal, target) / denominator)

    def _forecast(self, for_date) -> pd.DataFrame:
        day = self.features.loc[str(for_date)]
        forecast = day[self.signal].to_numpy(dtype=float) * self.coefficients[for_date.year]
        return (day[["ticker"]].rename(columns={"ticker": "symbol"})
                .assign(forecast=forecast))


if __name__ == "__main__":
    FalconForecastModel().gen()
