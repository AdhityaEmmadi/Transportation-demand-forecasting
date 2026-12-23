# TransitAI · Multi-station demand forecasting

An applied ML system for forecasting hourly subway entrance estimates at multiple stations. Combines direct XGBoost and LightGBM, seasonal baselines, time-ordered model selection, forecast uncertainty, Flask inference, a responsive dashboard, MLflow tracking, and containerized deployment.

**30,510 observed hourly records · 3 stations · 52,024 independent forecast-target pairs · 14.48% lower MAE**

## Independent benchmark — 2025

Every model was evaluated against raw (not smoothed) observed ridership on the same May–October 2025 windows. Model selection used only two expanding validation folds from 2024, followed by separate 2024 residual calibration. April 2025 is history-only warm-up. Forecasts start every six hours, so the 24-hour windows overlap.

| Station | Validation-selected method | Old architecture MAE | Selected 24h MAE | WAPE |
|---|---|---:|---:|---:|
| 40 St-Lowery St (Queens) | Trend-adjusted 4-week median | 39.76 | 30.18 | 10.55% |
| 50 St (Brooklyn) | Direct LightGBM | 13.43 | 12.30 | 14.12% |
| 14 St-Union Sq (Manhattan) | Trend-adjusted 4-week median | 263.36 | 228.17 | 8.19% |
| **Combined** | **Per-station selection** | **106.67** | **91.22** | **8.56%** |

Each station improved relative to the original recursive XGBoost architecture adapted to raw counts and trained on the same historical dates. Absolute errors vary with station size; WAPE (sum of absolute errors / sum of observed counts) normalizes scale. **8.56% WAPE is not a classification accuracy percentage.** Seasonal baselines won validation at two stations, reflecting evidence-driven model selection rather than using ML for its own sake.

![Independent benchmark WAPE by station](benchmark-v3.svg)

[Full evaluation and error breakdown by hour and forecast horizon](benchmark-v3.json) · [First single-station study](STUDY-2024.md) · [Original synthetic research demo](LEGACY.md)

## Architecture

```mermaid
flowchart LR
  A[MTA Open Data] --> B[Bounded station snapshots]
  B --> C[Validate hourly grid and missing values]
  C --> D[Known-time calendar and historical features]
  D --> E[2024 expanding validation folds]
  E --> F[XGBoost LightGBM and seasonal candidates]
  F --> G[Per-station model selection]
  G --> H[Separate residual calibration]
  H --> I[Independent 2025 backtest]
  H --> J[Native artifact registry]
  I --> K[MLflow metrics and monitoring report]
  J --> L[Flask forecast API and dashboard]
```

The native registry stores XGBoost JSON and LightGBM text artifacts plus snapshot SHA-256 and benchmark metadata. No model retraining occurs on the request path, and no external credentials are required. Registry loading rejects a mismatched data snapshot.

## Data and validity

- [2020–2024 MTA hourly dataset](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s) and [2025 onward](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-Beginning-2025/5wq4-mkjj). Stations 459, 61 and 602; April–October of each year in NYC local time (outside clock changes). The query sums fare/payment categories; transfers are not included.
- 30,510 observed hours of a 30,816-hour grid; unreported values remain missing and unobserved targets are never scored. The test includes repeated forecast-target pairs at different horizons.
- Features: lagged hourly counts, weekly seasonal median and variability, trend ratio, calendar, weekend and federal-holiday proxy. At horizon 24 the target's daily lag is still available at the forecast origin. No target smoothing or future realized weather.
- Candidates: daily and weekly naïve, four-week median, level-adjusted median, direct XGBoost, direct LightGBM and fixed blends. Lowest combined validation MAE selects the candidate before 2025 evaluation. Final models refit only through the pre-calibration 2024 period.
- Prediction intervals use demand-scaled, horizon-specific residual quantiles from separate calibration dates. Coverage and interval width are reported per station; temporal dependence limits any nominal coverage guarantee.
- The data represents estimates of entries, **not** actual platform occupancy, train capacity or live crowd forecasts. These results do not imply performance at all NYC stations or in another year.

## Run

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 for station switching, actual historical observations, forecasts, intervals, and model comparisons. `/single-station` and `/legacy` retain earlier study versions. The root-level `index.html` is a portable static replay of precomputed model outputs, not a live inference API.

### HTTP API

- `GET /api/v3/forecast?station=459&hours=24` — forecast, station, model, origin, timezone, lower and upper intervals. Supported station IDs 459, 61, 602; hours 1–24.
- `GET /api/v3/benchmark` — validation, holdout and interval metrics, data fingerprint, per-hour and per-horizon diagnostics.
- `GET /healthz` — readiness (registry and snapshot must match).
- `GET /api/v2/forecast` — prior single-station research endpoint.

### Reproduce, track, monitor

```bash
python fetch_snapshots.py       # optional: replaces snapshot from the official APIs
python transit_core.py          # refits and exports native registry and benchmark
python -m pip install -r requirements-mlops.txt
python track_experiment.py       # local MLflow experiment: parent + per-station runs
python monitor.py                # offline data quality / level drift check
python -m pip install pytest==8.3.5
python -m pytest -q
```

MLflow is local file-backed tracking; no external account. Thresholds in the offline monitor are illustrative, not a running alert service. Upstream revisions may change results; the SHA-256 distinguishes snapshots.

### Container

```bash
docker build -t transitai .
docker run --rm -p 5000:5000 transitai
```

Non-root Gunicorn, health check, and GitHub Actions test/build/HTTP smoke workflow. Docker build results depend on the remote CI runner.

## Next steps

Validate at new stations and on more recent untouched dates; incorporate planned service changes and issue-time weather; compare uncertainty across peaks and disruptions; automate periodic drift checks and retraining after data-quality validation. No claims of operational deployment or real-time ingest.
