# Racoon Model

Five features: historical residual 1h, additive 7-bar residual return, cross-sectional z-scored 4-bar half-life residual EMA (clipped ±3), EMA times DGS10 change in bp, EMA times rolling 20-observation yield-change standard deviation. Ridge lambda=1 with training RMS scaling, no intercept. Frozen coefficients are in raw feature units. Original raw baseline feature completeness is retained only as universe eligibility, to reproduce research 12. DGS10 uses a two-US-federal-business-day release buffer assumption (not verified vintage data). Intraday completed-bar information is used; team approval is required because the forecast API docstring states pre-open only. This implementation supports only 2025 held-out dates, not historical in-sample forecasts.

## Setup from repository root

Copy the original research input DGS10.csv into this folder, subject to team data policy. Import `selected_params.json` from completed research 11 (fit.py imports rather than refits). The file must contain the selected M4 parameters, feature configuration and dates. Do not tune using 2025 results.

```bash
cp research_local/raw_data/DGS10.csv Python/forecasts/MODEL_racoon_residual_rates/
PYTHONPATH=Python python -m forecasts.MODEL_racoon_residual_rates.racoon_residual_rates_fit
PYTHONPATH=Python python -m forecasts.MODEL_racoon_residual_rates.racoon_residual_rates_feature_gen
PYTHONPATH=Python python -m forecasts.MODEL_racoon_residual_rates.racoon_residual_rates_forecast_gen
```

Outputs: `data/forecasts/racoon_residual_rates/feature1.parquet` and `forecast.parquet`. The latter is indexed by ts with symbol and forecast columns. No target is read for generation. The original research training is performed in 04–11; this package deploys its frozen fit and does not independently reproduce model selection. Verify equality to 12's `forecasts_2025.parquet` before team use. Team portfolio metrics not yet available. Research held-out IC 0.014779, rank IC 0.015939 (common sample, 240 days), conditional on data timing assumptions. Relative to residual EMA, ΔIC=0.003006; relative to residual Ridge, ΔIC=0.000478 (HAC t=0.788). Source: https://fred.stlouisfed.org/series/DGS10.
