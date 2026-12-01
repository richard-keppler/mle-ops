from fastapi import FastAPI
from pydantic import Field, BaseModel
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from pathlib import Path
from src.preprocess import ROOT_DIR, prepare_features
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"

ml = {}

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


@app.get("/health")
def healthcheck():
    return {"message": "API works!"}

@app.post("/predict", response_model=Answer)
def predict(request: TripRequest):
    df = pd.DataFrame([request.model_dump()])
    features = prepare_features(df)
    pred = ml["model"].predict(features.to_dict(orient="records"))
    return Answer(trip_duration=float(pred[0]))
