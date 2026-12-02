# NYC Taxi Trip Duration – MLOps Workflow

A notebook-based model that predicts the duration of NYC Green Taxi trips, turned into a reproducible
MLOps workflow: versioned data and pipeline (DVC), experiment tracking and model registry (MLflow),
automated retraining (GitHub Actions), a prediction API (FastAPI, Docker) and monitoring
(Prometheus, Grafana, Evidently).

```
NYC TLC data ──▶ DVC pipeline: prepare_data ──▶ train_model ──▶ models/model.joblib + metrics.json
                                                     │
                                                     └──▶ MLflow (runs, registry alias "production")

GitHub Actions: on push / PR ──▶ uv sync ──▶ dvc repro ──▶ upload model + MLflow data as artifact

docker compose:  api (:8000) ◀── scrape /metrics ── prometheus (:9090) ◀── grafana (:3000)

API ──▶ logs/requests.csv ──▶ Evidently ◀── January training data ──▶ reports/*.html
```

## Project Structure

| Path | Purpose |
|---|---|
| `src/preprocess.py` | Download, load and clean the data; shared feature function for training and serving |
| `src/train.py` | Train a `DictVectorizer` + `LinearRegression` pipeline, log to MLflow, register the model |
| `src/api.py` | FastAPI service with `/health`, `/predict` and Prometheus `/metrics`; logs every request |
| `src/send_requests.py` | Sends real February trips to the API to simulate traffic |
| `src/generate_report.py` | Evidently reports: drift of logged API requests, model quality January vs. February |
| `dvc.yaml`, `dvc.lock` | Pipeline stages `prepare_data` → `train_model` |
| `Dockerfile`, `docker-compose.yaml` | API image and the monitoring stack |
| `monitoring/` | Prometheus scrape config, Grafana datasource and dashboard (provisioned) |
| `tests/test_api.py` | Smoke tests for the API and preprocessing |
| `.github/workflows/workflow.yaml` | Retraining workflow |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
uv run dvc repro          # downloads January 2024 data and trains the model
uv run dvc metrics show   # RMSE of the trained model
```

`dvc repro` only reruns stages whose inputs changed. Runs are tracked in `mlflow.db`; inspect them with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` (on macOS port 5000 is
used by AirPlay). Every training run logs parameters, the RMSE and the model, and registers a new
version of `green-taxi-ride-duration` with the alias `production`.

![MLflow training runs](images/mlflow-runs.png)

![MLflow registered model](images/mlflow-model.png)

## Tests

```bash
uv run pytest
```

Smoke tests in `tests/test_api.py` check `/health`, `/predict` (plausible result, request logging,
`422` for invalid input), `/metrics`, and the preprocessing (IDs cast to strings, cleaning filters).
They need the trained model, so run `dvc repro` first; CI runs them right after training.

## Prediction API

```bash
uv run uvicorn src.api:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.5}'
# {"trip_duration": 12.29}
```

Inputs are validated with Pydantic (location IDs 1–265, distance 0.1–100 miles); invalid requests
return `422`. The location IDs are cast to strings with the same function as in training, so the
model sees them as categories (no training-serving skew). Interactive docs: http://127.0.0.1:8000/docs

## Monitoring

### Prometheus & Grafana

```bash
docker compose up --build -d
uv run python src/send_requests.py     # ~200 requests with February trips
```

| Service | URL |
|---|---|
| API | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 (Status → Targets: `taxi_api` should be UP) |
| Grafana | http://localhost:3000 → dashboard "Taxi Ride Duration API" (anonymous read access; admin / admin to edit) |

The API exposes `predictions_total`, `predicted_duration_minutes` (histogram) and
`request_latency_seconds` (histogram). Datasource and dashboard are provisioned from
`monitoring/grafana/`, so they are available right after start. The dashboard shows API status,
total predictions, predictions per second, average predicted duration, latency (p50/p95) and the
distribution of predictions.

![Grafana dashboard](images/grafana-dashboard.png)

![Prometheus target](images/prometheus-targets.png)

### Evidently Reports

Every `/predict` call is appended to `logs/requests.csv` (timestamp, inputs, prediction). With
Docker Compose the folder is mounted into the API container, so the log is available on the host.

```bash
uv run python src/generate_report.py
open reports/api_drift_report.html reports/model_quality_report.html
```

| Report | Reference | Current | Content |
|---|---|---|---|
| `api_drift_report.html` | 10,000 January trips (training data) with model predictions | requests logged by the API | `DataDriftPreset` on inputs and predictions |
| `model_quality_report.html` | 10,000 January trips | 10,000 February trips | `DataDriftPreset` + `RegressionPreset` (needs the true duration, which the API log does not have) |

Location IDs are declared as categorical columns so Evidently applies categorical drift tests.

![Evidently drift report on API requests](images/evidently-api-drift.png)

## Results

| | January (train) | February (new data) |
|---|---|---|
| Trips after cleaning | 52,386 | 49,545 |
| RMSE (minutes) | 4.97 | 5.08 |
| MAE (minutes) | 3.36 | 3.43 |
| Mean trip distance (miles) | 2.72 | 2.74 |
| Mean duration (minutes) | 13.56 | 13.65 |

The held-out test RMSE of the trained model is **5.07 minutes**.

**Model quality report (January vs. February, 10,000 trips each):** no drift in any column
(0 of 5; trip distance 0.03, duration 0.03, predictions 0.02 normalised Wasserstein distance; location
IDs ≈ 0.08 Jensen-Shannon distance, threshold 0.1). MAE moves from 3.44 to 3.50 minutes. The model
is still valid for February.

**API drift report (January vs. ~1,300 logged requests with February trips):** trip distance and
predictions show no drift, but both location IDs are flagged (Jensen-Shannon distance 0.28 and 0.19).
The same February trips do not drift in the 10,000-trip comparison, so this flag mostly reflects
the small request sample spread over ~260 location categories rather than a real change in demand.
It shows why drift results always need a sufficiently large current window and a look at model
quality before triggering retraining.

![Evidently model quality report](images/evidently-model-quality.png)

## CI: Automated Retraining

`.github/workflows/workflow.yaml` runs on pushes to `main`, on pull requests and manually, but only
when code, pipeline or dependencies change. It installs the locked environment with uv, runs
`dvc repro`, prints the metrics, runs the smoke tests and uploads the model, `metrics.json` and the MLflow data as a
build artifact.

![GitHub Actions runs](images/github-actions.png)

## Limitations

- `trip_distance` is the distance measured by the taximeter **during** the trip. The model can
  therefore explain or replay completed trips, but it cannot predict the duration at pickup time.
- The model is a deliberately simple linear regression on three features; the focus of this
  project is the workflow around it, not model accuracy.
- MLflow uses a local SQLite store; in CI the tracking data is kept only as a build artifact.
