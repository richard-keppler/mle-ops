from fastapi import FastAPI, Response
from pydantic import Field, BaseModel
import pandas as pd
import joblib
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from src.preprocess import ROOT_DIR, prepare_features
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
REQUEST_LOG_PATH = Path(os.getenv("REQUEST_LOG_PATH", ROOT_DIR / "logs" / "requests.csv"))

ml = {}
log_lock = threading.Lock()
PREDICTION_COUNTER = Counter("predictions_total", "Total number of predictions")
PREDICTED_DURATION = Histogram("predicted_duration_minutes", "Duration of predictions", 
                               buckets=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60])
REQUEST_LATENCY = Histogram("request_latency_seconds", "Latency of request")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["model"] = joblib.load(MODEL_PATH)
    yield
    ml.clear()

app = FastAPI(lifespan=lifespan)

class TripRequest(BaseModel):
    PULocationID: int = Field(ge=1, le=265)
    DOLocationID: int = Field(ge=1, le=265)
    trip_distance: float = Field(ge=0.1, le=100)

class Answer(BaseModel):
    trip_duration: float


def log_request(data, prediction):
    row = pd.DataFrame([{"timestamp": datetime.now(timezone.utc).isoformat(), **data, "prediction": prediction}])
    with log_lock:
        REQUEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(REQUEST_LOG_PATH, mode="a", header=not REQUEST_LOG_PATH.exists(), index=False)


@app.get("/health")
def healthcheck():
    return {"message": "API works!"}

@app.post("/predict", response_model=Answer)
def predict(request: TripRequest):
    with REQUEST_LATENCY.time():
        df = pd.DataFrame([request.model_dump()])
        features = prepare_features(df)
        pred = ml["model"].predict(features.to_dict(orient="records"))
        pred_number = float(pred[0])
        PREDICTION_COUNTER.inc()
        PREDICTED_DURATION.observe(pred_number)
    log_request(request.model_dump(), pred_number)
    return Answer(trip_duration=pred_number)

@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)