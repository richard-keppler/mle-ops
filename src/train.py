import json
import logging
import os
import joblib
import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from preprocess import (
    COLOR,
    FEATURES,
    MONTH,
    ROOT_DIR,
    TARGET,
    YEAR,
    build_training_data,
    get_data_path,
    load_data,
)
logging.getLogger("mlflow.utils").setLevel(logging.WARNING)
EXPERIMENT_NAME = "green-taxi-monitoring"
MODEL_NAME = "green-taxi-ride-duration"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def setup_mlflow() -> None:
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)


def train_model(X_train, y_train) -> Pipeline:
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)
    return pipeline


def evaluate_model(pipeline: Pipeline, X_test, y_test) -> float:
    y_pred = pipeline.predict(X_test.to_dict(orient="records"))
    return root_mean_squared_error(y_test, y_pred)


def save_model(pipeline: Pipeline, rmse: float) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"rmse": rmse}, indent=2))


def register_model(model_info, run_id: str) -> None:
    client = MlflowClient()
    try:
        client.create_registered_model(
            name=MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    mv = client.create_model_version(
        name=MODEL_NAME,
        source=model_info.model_uri,
        model_id=model_info.model_id,
        run_id=run_id,
    )
    client.set_registered_model_alias(
        name=MODEL_NAME, version=mv.version, alias="production"
    )
    print(f"Registered model: {MODEL_NAME}, version {mv.version}, alias: production")


def main() -> None:
    data_path = get_data_path(COLOR, YEAR, MONTH)
    X, y = build_training_data(load_data(data_path))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    setup_mlflow()
    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "developer": os.getenv("DEVELOPER", "unknown"),
                "dataset": f"{COLOR}-taxi",
                "year": YEAR,
                "month": MONTH,
                "features": FEATURES,
                "target": TARGET,
            }
        )
        mlflow.log_params({"test_size": TEST_SIZE, "random_state": RANDOM_STATE})
        pipeline = train_model(X_train, y_train)
        rmse = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metric("rmse", rmse)
        print(f"RMSE: {rmse:.4f}")
        save_model(pipeline, rmse)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        register_model(model_info, run.info.run_id)


if __name__ == "__main__":
    main()
