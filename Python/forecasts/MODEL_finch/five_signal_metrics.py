"""Cross-sectional correlations of Finch member scores by date."""
import numpy as np
import pandas as pd


def daily_ic(predictions, models):
    """Correlate predictions with one-day targets at each hour, then average per date."""
    hours = []
    for ts, stocks in predictions.groupby("ts", sort=False):
        values = stocks[["ret", *models]].to_numpy(dtype=float)
        centered = values - values.mean(axis=0)
        norm = np.linalg.norm(centered, axis=0)
        denominator = norm[0] * norm[1:]
        # A flat forecast supplies no cross-sectional ranking at this hour.
        ic = np.divide(centered[:, 0] @ centered[:, 1:], denominator,
                       out=np.zeros(len(models)), where=denominator > 0)
        hours.append([ts.date(), len(stocks), *ic])
    hourly = pd.DataFrame(hours, columns=["date", "stocks", *models])
    by_date = hourly.groupby("date", sort=True)
    result = by_date[models].mean()
    result["decision_hours"] = by_date.size()
    result["stock_hours"] = by_date["stocks"].sum()
    return result
