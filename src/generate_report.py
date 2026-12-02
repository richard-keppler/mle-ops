import joblib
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
REPORT_DIR = ROOT_DIR / "reports"
REPORT_PATH = REPORT_DIR / "drift_report.html"
REFERENCE_MONTH = 1
CURRENT_MONTH = 2
SAMPLE_SIZE = 10000


def load_month(month, model):
    df = clean_data(load_data(download_data(month=month)))
    df = df[FEATURES + [TARGET]].sample(n=SAMPLE_SIZE, random_state=42)
    features = prepare_features(df)
    df["prediction"] = model.predict(features.to_dict(orient="records"))
    return df

def generate_report():
    model = joblib.load(MODEL_PATH)
    reference = load_month(REFERENCE_MONTH, model)
    current = load_month(CURRENT_MONTH, model)
    definition = DataDefinition(
        numerical_columns=NUMERICAL_FEATURES + [TARGET, "prediction"],
        categorical_columns=CATEGORICAL_FEATURES,
        regression=[Regression(target=TARGET, prediction="prediction")],
    )
    reference_data = Dataset.from_pandas(reference, data_definition=definition)
    current_data = Dataset.from_pandas(current, data_definition=definition)
    report = Report([DataDriftPreset(), RegressionPreset()])
    result = report.run(current_data=current_data, reference_data=reference_data)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    path = generate_report()
    print(f"Report saved at {path}")
