"""Export Raven's original annual walk-forward predictions without changing its model."""
from pathlib import Path
from datetime import date
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm


def reconstruct(feature, target, features, train_start, test_start, years):
    # Same feature-day cutoff, join and final training sample as Raven fit.py.
    if not isinstance(feature.index, pd.DatetimeIndex) or feature.index.tz is None:
        raise ValueError('Expected Raven feature file with timezone-aware DatetimeIndex')
    days = np.unique(feature.index.date)
    print(f'Raven feature coverage: {days[0]} .. {days[-1]}')
    if days[0] > train_start or days[-1] < date(2024, 12, 30):
        raise ValueError('Raven feature file does not cover the historical training period.')
    def last_day_before(cutoff):
        earlier = days[days < cutoff]
        if not len(earlier):
            raise ValueError(f'No feature dates before {cutoff}')
        return earlier[-1]
    d = feature.reset_index().merge(target.reset_index(), on=['ts', 'ticker'], how='inner', validate='one_to_one')
    dates = d.ts.dt.date
    train = d.loc[(dates >= train_start) & (dates < last_day_before(test_start)), ['ts','ticker',*features,'ret']].sort_values('ts', ignore_index=True)
    train_date = train.ts.dt.date
    if not np.isfinite(train[[*features,'ret']].to_numpy(float)).all():
        raise ValueError('Nonfinite training data; inspect original Raven fit inputs.')
    predictions, daily = [], []
    for year in years:
        cutoff = last_day_before(date(year,1,1))
        mask = train_date < cutoff
        rows = train.loc[(train_date >= date(year,1,1)) & (train_date < date(year+1,1,1))].copy()
        if not mask.any() or rows.empty:
            raise ValueError(f'Missing fitting or evaluation rows for {year}')
        beta = sm.OLS(train.loc[mask,'ret'], train.loc[mask,features].astype(np.float64)).fit().params
        rows['forecast'] = rows[features] @ beta
        ic = rows.groupby('ts')[['forecast','ret']].apply(lambda g: g.forecast.corr(g.ret))
        ic = ic.groupby(ic.index.date).mean()
        daily.append(ic)
        predictions.append(rows[['ts','ticker','forecast']])
        print(f'{year}: fit through {train_date[mask].max()}, {len(rows):,} OOF rows, IC={ic.mean():.6f}, beta={beta.to_dict()}')
    out = pd.concat(predictions, ignore_index=True).sort_values(['ts','ticker']).reset_index(drop=True)
    if out.duplicated(['ts','ticker']).any() or not np.isfinite(out.forecast).all():
        raise ValueError('Invalid OOF output')
    s = pd.concat(daily).dropna().sort_index()
    x = s.to_numpy(float); z = x-x.mean(); n = len(z); lag = min(5,n-1)
    lrv = z@z/n + 2*sum((1-k/(lag+1))*(z[k:]@z[:-k])/n for k in range(1,lag+1))
    t = x.mean()/np.sqrt(lrv/n) if lrv>0 else np.nan
    print(f'Raven OOF IC={s.mean():.8f}, HAC t={t:.6f}, days={n}, rows={len(out):,}')
    return out, s.mean(), t


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'Python'))
    from forecasts.MODEL_chihuahuan_raven.chihuahuan_raven_fit import FEATURES, TRAIN_START, TEST_START, VALIDATION_YEARS
    feature = pd.read_parquet(root/'data/forecasts/chihuahuan_raven/feature1.parquet')
    target = pd.read_parquet(root/'data/target/1h_bar.parquet')
    out, ic, t = reconstruct(feature, target, list(FEATURES), TRAIN_START, TEST_START, VALIDATION_YEARS)
    # The supplied Raven report gives IC 0.0151 and HAC t 4.55 (rounded).
    if f'{ic:.4f}' != '0.0151' or f'{t:.2f}' != '4.55':
        raise ValueError('OOF metrics do not match the rounded Raven report (0.0151, 4.55). Check source data/version before using the predictions.')
    path = root/'research_local/results/raven_oof_forecast.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Will not overwrite existing file: {path}')
    out.to_parquet(path, index=False, compression='zstd')
    print(f'PASS: Raven report IC and HAC t match at displayed precision. Saved {path}')

if __name__ == '__main__':
    main()
