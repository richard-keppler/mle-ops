import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.preprocess import CATEGORICAL_FEATURES, FEATURES, TARGET, clean_data, prepare_features

TRIP = {"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.5}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "REQUEST_LOG_PATH", tmp_path / "requests.csv")
    with TestClient(api.app) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_returns_plausible_duration(client):
    response = client.post("/predict", json=TRIP)
    assert response.status_code == 200
    assert 1 <= response.json()["trip_duration"] <= 60


def test_predict_logs_request(client):
    client.post("/predict", json=TRIP)
    log = pd.read_csv(api.REQUEST_LOG_PATH)
    assert len(log) == 1
    assert log.loc[0, "PULocationID"] == 74


@pytest.mark.parametrize(
    "trip",
    [
        {**TRIP, "PULocationID": 0},
        {**TRIP, "DOLocationID": 999},
        {**TRIP, "trip_distance": 0},
        {"PULocationID": 74, "DOLocationID": 75},
    ],
)
def test_predict_rejects_invalid_input(client, trip):
    assert client.post("/predict", json=trip).status_code == 422


def test_metrics_count_predictions(client):
    client.post("/predict", json=TRIP)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "predictions_total" in response.text


def test_prepare_features_casts_ids_to_str():
    df = pd.DataFrame([TRIP])
    features = prepare_features(df)
    assert list(features.columns) == FEATURES
    assert all(pd.api.types.is_string_dtype(features[col]) for col in CATEGORICAL_FEATURES)
    assert features.loc[0, "PULocationID"] == "74"


def test_clean_data_filters_durations_and_distances():
    start = pd.Timestamp("2024-01-01 10:00")
    df = pd.DataFrame(
        {
            "lpep_pickup_datetime": [start] * 4,
            "lpep_dropoff_datetime": [start + pd.Timedelta(minutes=m) for m in [10, 0.5, 90, 10]],
            "trip_distance": [2.0, 2.0, 2.0, 0.0],
            "PULocationID": [1] * 4,
            "DOLocationID": [2] * 4,
        }
    )
    cleaned = clean_data(df)
    assert len(cleaned) == 1
    assert cleaned[TARGET].iloc[0] == 10
