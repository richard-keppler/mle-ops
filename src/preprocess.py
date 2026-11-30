"""Download, load and preprocess the green taxi trip data."""

from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
COLOR = "green"
YEAR = 2024
MONTH = 1
CATEGORICAL_FEATURES = ["PULocationID", "DOLocationID"]
NUMERICAL_FEATURES = ["trip_distance"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "duration"


def get_data_path(color: str = COLOR, year: int = YEAR, month: int = MONTH) -> Path:
    return DATA_DIR / f"{color}_tripdata_{year}-{month:02d}.parquet"


def download_data(color: str = COLOR, year: int = YEAR, month: int = MONTH) -> Path:
    data_path = get_data_path(color, year, month)
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/{data_path.name}"
        urlretrieve(url, data_path)
    return data_path


def load_data(data_path: Path) -> pd.DataFrame:
    return pd.read_parquet(data_path)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df[FEATURES].copy()
    features[CATEGORICAL_FEATURES] = features[CATEGORICAL_FEATURES].astype(str)
    return features


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[df[TARGET].between(1, 60)]
    df = df[df["trip_distance"].between(0.1, 100)]
    return df


def build_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cleaned = clean_data(df)
    return prepare_features(cleaned), cleaned[TARGET]

if __name__ == "__main__":
    path = download_data()
    print(f"Data available at {path}")