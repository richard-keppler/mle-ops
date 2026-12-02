import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, RegressionPreset
from preprocess import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERICAL_FEATURES,
    ROOT_DIR,
    TARGET,
    clean_data,
    download_data,
    load_data,
    prepare_features,
)
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
REQUEST_LOG_PATH = ROOT_DIR / "logs" / "requests.csv"
REPORT_DIR = ROOT_DIR / "reports"
DRIFT_REPORT_PATH = REPORT_DIR / "api_drift_report.html"
QUALITY_REPORT_PATH = REPORT_DIR / "model_quality_report.html"
REFERENCE_MONTH = 1
CURRENT_MONTH = 2
SAMPLE_SIZE = 10000
MIN_REQUESTS = 50


def load_month(month, model):
    df = clean_data(load_data(download_data(month=month)))
    df = df[FEATURES + [TARGET]].sample(n=SAMPLE_SIZE, random_state=42)
    features = prepare_features(df)
    df["prediction"] = model.predict(features.to_dict(orient="records"))
    return df


def load_requests():
    if not REQUEST_LOG_PATH.exists():
        raise FileNotFoundError(f"No request log at {REQUEST_LOG_PATH}. Send requests to the API first.")
    requests = pd.read_csv(REQUEST_LOG_PATH)
    if len(requests) < MIN_REQUESTS:
        raise ValueError(f"Only {len(requests)} logged requests, need at least {MIN_REQUESTS}.")
    return requests[FEATURES + ["prediction"]]


def save_report(report, reference, current, definition, path):
    result = report.run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result.save_html(str(path))
    return path


def api_drift_report(reference):
    current = load_requests()
    definition = DataDefinition(
        numerical_columns=NUMERICAL_FEATURES + ["prediction"],
        categorical_columns=CATEGORICAL_FEATURES,
    )
    reference = reference[FEATURES + ["prediction"]]
    return save_report(Report([DataDriftPreset()]), reference, current, definition, DRIFT_REPORT_PATH)


def model_quality_report(reference, model):
    current = load_month(CURRENT_MONTH, model)
    definition = DataDefinition(
        numerical_columns=NUMERICAL_FEATURES + [TARGET, "prediction"],
        categorical_columns=CATEGORICAL_FEATURES,
        regression=[Regression(target=TARGET, prediction="prediction")],
    )
    report = Report([DataDriftPreset(), RegressionPreset()])
    return save_report(report, reference, current, definition, QUALITY_REPORT_PATH)


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    reference = load_month(REFERENCE_MONTH, model)
    print(f"Report saved at {api_drift_report(reference)}")
    print(f"Report saved at {model_quality_report(reference, model)}")
