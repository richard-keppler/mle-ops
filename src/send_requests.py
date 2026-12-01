import os
import time

import requests

from preprocess import FEATURES, clean_data, download_data, load_data

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")
N_REQUESTS = 200
DELAY = 0.2
MONTH = 2


def load_requests(n: int = N_REQUESTS) -> list[dict]:
    path = download_data(month=MONTH)
    df = clean_data(load_data(path))
    sample = df[FEATURES].sample(n=n, random_state=42)
    return sample.to_dict(orient="records")


def send_requests(rows: list[dict]) -> None:
    for i, row in enumerate(rows, start=1):
        response = requests.post(API_URL, json=row, timeout=5)
        response.raise_for_status()
        if i % 20 == 0:
            print(f"{i}/{len(rows)}: {row} -> {response.json()}")
        time.sleep(DELAY)


if __name__ == "__main__":
    send_requests(load_requests())
