# TransitAI 2.0 · Station-level demand forecasting

Forecast the next 1–24 hours of estimated subway entries using real hourly MTA data, direct multi-horizon XGBoost, strong seasonal benchmarks, and empirically calibrated forecast intervals. A Flask dashboard exposes the forecast, uncertainty, and holdout evaluation; the original synthetic demo is preserved at `/legacy`.

## Results on the same chronological holdout

Station 459, 40 St-Lowery St (7), Queens, NYC. The raw counts are never smoothed. Lower is better.

| Model | 6h MAE | 24h MAE | 24h RMSE | 24h WAPE |
|---|---:|---:|---:|---:|
| Original recursive architecture (adapted to raw counts) | 48.02 | 50.93 | 89.56 | 17.60% |
| Repeat previous day | 69.12 | 67.34 | 137.90 | 23.26% |
| Repeat previous week | 30.36 | 30.57 | 61.01 | 10.56% |
| Median of preceding four weeks | 22.49 | 22.71 | 46.10 | 7.85% |
| **Direct XGBoost (validation-selected)** | **26.73** | **26.98** | **49.69** | **9.32%** |
| 50/50 XGBoost + seasonal median | 21.98 | 22.21 | 39.79 | 7.67% |

The selected model reduces 24h MAE by **47.0%** relative to the adapted original architecture, and 6h MAE by **44.3%**. The blended model performed better on the final test, but was not chosen after seeing it; the validation-selected model remains deployed. This is an offline research demo, not a live production system. No direct comparison is made with the older synthetic benchmark.

![Observed forecast benchmark, MAE by model](benchmark-v2.svg)

### Data and validation

- Official [MTA Subway Hourly Ridership: 2020–2024](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s), station 459, NYC local time, April 1–October 31, 2024. Sum of estimates across fare/payment categories, excluding transfers. The bounded interval deliberately avoids daylight-saving clock changes.
- 5,092 observed hours in a 5,136-hour grid; 44 unreported hours stay missing. Missing targets excluded; seasonal missing values fall back to available history. No lookahead, zero-filling or interpolating ground truth.
- Chronological partitions: first 60% train, next 15% model selection, next 10% residual calibration, last 15% final test (starts September 29, 2024, 21:00). All target windows stay inside their respective partition; origins every 3 hours for training and 6 hours for evaluation (overlapping forecast windows).
- Direct pooled model predicts each horizon using calendar, federal-holiday proxy, observed lagged values and four-week seasonal statistics; unlike the recursive reference, predictions aren't fed back as inputs. A separate raw-count recursive reference retains the original feature set and model configuration, trained on identical dates.
- 750 1–6h and 3,000 1–24h scored forecast/target pairs. WAPE = total absolute error / total observed ridership. Nominal 90% horizon-specific residual interval covered **94.37%** of holdout targets, with mean width 174.88 riders. Overlapping, temporally dependent errors mean nominal coverage is not a theoretical guarantee.
- [Machine-readable experiment results](benchmark-v2.json) include validation scores, partition dates, metrics, calibration widths and source data SHA-256. `python forecast_v2.py` regenerates the file. No model selection on the test set.

## Run locally

Python 3.12; no API key required for the bundled data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The first request trains a deterministic model and populates an in-process cache; subsequent requests reuse it. Plotly chart assets load from a CDN. The benchmark can also run offline:

```bash
python forecast_v2.py
python -m pip install pytest==8.3.5
python -m pytest -q
```

### API

- `GET /api/v2/forecast?hours=24` — selected model, origin, timezone, predictions, lower/upper interval. 1–24 integer hours; invalid horizons return HTTP 400.
- `GET /api/v2/benchmark` — validation and holdout metrics, source period and interval coverage.
- `GET /healthz` — readiness, after the model can initialize.
- `GET /legacy` — preserved synthetic demonstration ([original docs](LEGACY.md)).

The packaged CSV is a historical snapshot, not a current feed. To reproduce the download from the official source, run `python fetch_mta.py`; upstream revisions may change the hash and results.

### Container

```bash
docker build -t transitai-v2 .
docker run --rm -p 5000:5000 transitai-v2
```

The container uses a non-root Gunicorn worker; health checks initialize and verify the model. Image build has not been tested in the current workspace.

## Next experiments before operational use

Validate on new dates and other stations; use multiple rolling validation folds; add service disruption, school calendar and issue-time weather forecasts; compare station-specific models and the blended model on a new untouched holdout. Track data quality/drift and latency, quantify differences by peak hour and station, and evaluate uncertainty by horizon and demand regime. Station entries do not represent occupancy or available train capacity.
