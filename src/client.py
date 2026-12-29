"""HTTP adapter for the planner. Keep original customer IDs local."""
import numpy as np
import requests

from src import config
from src.features import RAW_COLUMNS


class APIError(Exception):
    pass


def request(path, payload=None):
    try:
        response = requests.request(
            "GET" if payload is None else "POST", config.API_URL + path,
            json=payload, timeout=(3, 30), allow_redirects=False)
        if response.status_code == 503:
            raise APIError("Service unavailable. " + str(response.json().get("detail", "")))
        if response.status_code == 422:
            raise APIError("Invalid customer data. Check tenure, charges and service combinations.")
        if response.status_code != 200:
            raise APIError(f"{path} returned HTTP {response.status_code}.")
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise APIError("Cannot reach FastAPI. Run python -m src.api or select Local.") from exc


def batch_scores(rows, model):
    probabilities = []
    for offset in range(0, len(rows), 1000):
        records = rows[RAW_COLUMNS].iloc[offset:offset + 1000].to_dict("records")
        for i, row in enumerate(records, start=offset):
            row["customerID"] = str(i)
        result = request("/predict-batch", records)
        if not isinstance(result, list) or len(result) != len(records):
            raise APIError("Incomplete batch response. No list generated.")
        for row, prediction in zip(records, result):
            if (not isinstance(prediction, dict) or prediction.get("customerID") != row["customerID"]
                    or prediction.get("model") != model):
                raise APIError("Unexpected prediction order or model. Retry the request.")
            p = prediction.get("probability")
            if type(p) not in (float, int) or not 0 <= p <= 1:
                raise APIError("Invalid churn probability.")
            probabilities.append(p)
    return np.array(probabilities)
