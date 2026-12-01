# Finch

Finch predicts the next trading day's residual return at the project's hourly decision times. It gives equal weight to five signals. Each is standardized across the stocks available at that hour, clipped to three standard deviations, and set to zero when missing.

| Signal | Input and interpretation |
| --- | --- |
| `mid_anchor` | Reversal of a stock's Nasdaq quote midpoint relative to its sector over the past five days |
| `rank_pressure` | Hourly residual returns, sector-relative prices and volume-weighted price proxies, combined by ridge regression |
| `path` | A 35-bar price, volume and residual-return history, summarized by fixed random filters and ridge regression |
| `book` | Persistent pressure from displayed sizes and order counts on the best bid and ask |
| `quality` | Sector-relative JKP quality, lagged by two month-ends |

The two ridge models refit annually using labels realized before the forecast year. Their historical training sample uses the intersection with the project's Raven feature coverage, as in the original experiment. The five Finch scores supply the predictors. Raven's forecast is a benchmark in the report.

The five members and equal weights were selected on 2020–2022 and checked on 2023–2024. The three price members and the full five-way blend were fixed before the original 2025 comparison. The two ridge fits use complete seven-bar windows on the exchange clock. The forecast analytics report uses the repository's published target for comparability with other models.

A pooled, no-intercept slope expresses the blend in return units. For every year boundary, calibration keeps only published targets whose seven residuals and underlying opening prices were observable before January 1. A stock with missing bars can take longer than one trading day to complete its window.

The forecast file uses the final development-period slope throughout. Its 2020–2024 rows show historical scores and its 2025 rows use the slope fixed before the test year. The fit script also reports the slopes available at each earlier year boundary. Historical IC tables group published outcomes by decision date.

## Reproduce

Run the commands from the repository root in the project's Python environment. The published features cover January 2, 2020 through December 30, 2025. Generating forecasts from the published features takes only the first command.

```sh
python Python/forecasts/MODEL_finch/finch_forecast_gen.py
```

To rebuild the features, choose a cache directory with room for the four intermediate data sets. The path and pressure stages fit their annual readouts there. Each stage can also be run individually with `quotes`, `fundamentals`, `pressure` or `path`.

```sh
python Python/forecasts/MODEL_finch/five_signals.py all --cache /tmp/finch-members
python Python/forecasts/MODEL_finch/finch_feature_gen.py --cache /tmp/finch-members
python Python/forecasts/MODEL_finch/finch_fit.py
python Python/forecasts/MODEL_finch/finch_forecast_gen.py
```

The cost script builds both daily portfolios and summarizes the 15:00 buffered Finch portfolio by year from the same daily returns. These figures include the quoted half-spread on turnover. The summary, daily returns and annual table are written to `data/forecasts/finch/costs/`.

```sh
python Python/forecasts/MODEL_finch/finch_cost_book.py
quarto render notebooks/forecastmodel/finch/finch_forecast_analytics.qmd
```

Rendering needs Quarto, a PDF engine and a Python kernel with the repository's scientific packages, `ipykernel`, `nbformat`, `nbclient` and `pyyaml`. See the [forecast analytics report](../../../notebooks/forecastmodel/finch/finch_forecast_analytics.pdf) for results.
