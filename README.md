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

Evidently: January (reference) vs. February (current) ──▶ reports/drift_report.html
```

## Project Structure

| Path | Purpose |
|---|---|
| `src/preprocess.py` | Download, load and clean the data; shared feature function for training and serving |
| `src/train.py` | Train a `DictVectorizer` + `LinearRegression` pipeline, log to MLflow, register the model |
| `src/api.py` | FastAPI service with `/health`, `/predict` and Prometheus `/metrics` |
| `src/send_requests.py` | Sends real February trips to the API to simulate traffic |
| `src/generate_report.py` | Evidently data-drift and regression-quality report |
| `dvc.yaml`, `dvc.lock` | Pipeline stages `prepare_data` → `train_model` |
| `Dockerfile`, `docker-compose.yaml` | API image and the monitoring stack |
| `monitoring/` | Prometheus scrape config, Grafana datasource and dashboard (provisioned) |
| `.github/workflows/workflow.yaml` | Retraining workflow |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
uv run dvc repro          # downloads January 2024 data and trains the model
uv run dvc metrics show   # RMSE of the trained model
```

`dvc repro` only reruns stages whose inputs changed. Runs are tracked in `mlflow.db`; inspect them with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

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
| Grafana | http://localhost:3000 (admin / admin) → dashboard "Taxi Ride Duration API" |

The API exposes `predictions_total`, `predicted_duration_minutes` (histogram) and
`request_latency_seconds` (histogram). Datasource and dashboard are provisioned from
`monitoring/grafana/`, so they are available right after start. The dashboard shows API status,
total predictions, predictions per second, average predicted duration, latency (p50/p95) and the
distribution of predictions.

### Evidently Drift Report

```bash
uv run python src/generate_report.py
open reports/drift_report.html
```

The report compares 10,000 trips from January 2024 (training data, reference) with February 2024
(current) using `DataDriftPreset` and `RegressionPreset`. Location IDs are declared as categorical
columns so Evidently applies categorical drift tests.

## Results

| | January (train) | February (new data) |
|---|---|---|
| Trips after cleaning | 52,386 | 49,545 |
| RMSE (minutes) | 4.97 | 5.08 |
| MAE (minutes) | 3.36 | 3.43 |
| Mean trip distance (miles) | 2.72 | 2.74 |
| Mean duration (minutes) | 13.56 | 13.65 |

The held-out test RMSE of the trained model is **5.07 minutes**. Between January and February the
distributions of trip distance, duration and predictions barely move (normalised Wasserstein
distance ≈ 0.01, far below the usual drift threshold of 0.1), and the error increases only slightly.
The model is therefore still valid for February; a clear rise in drift or RMSE would trigger
retraining via the GitHub Actions workflow.

## CI: Automated Retraining

`.github/workflows/workflow.yaml` runs on pushes to `main`, on pull requests and manually, but only
when code, pipeline or dependencies change. It installs the locked environment with uv, runs
`dvc repro`, prints the metrics and uploads the model, `metrics.json` and the MLflow data as a
build artifact.

## Limitations

- `trip_distance` is the distance measured by the taximeter **during** the trip. The model can
  therefore explain or replay completed trips, but it cannot predict the duration at pickup time.
- The model is a deliberately simple linear regression on three features; the focus of this
  project is the workflow around it, not model accuracy.
- MLflow uses a local SQLite store; in CI the tracking data is kept only as a build artifact.
