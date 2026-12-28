import json

import joblib
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config
from src.api import EXAMPLE, app
from src.campaign import candidates, logits, score
from src.data import load_data
from src.features import RAW_COLUMNS, build_preprocessor


@pytest.fixture(scope="module")
def trained():
    data = load_data().iloc[:160]
    estimator = candidates()["XGBoost"][0].set_params(n_estimators=5)
    pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
    pipe.fit(data[RAW_COLUMNS], data.Churn.eq("Yes"))
    calibration = LogisticRegression().fit(logits(pipe, data), data.Churn.eq("Yes"))
    return pipe, calibration


@pytest.fixture
def client(tmp_path, monkeypatch, trained):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "report.json")
    monkeypatch.setattr(config, "DATA_PATH", tmp_path / "unused.csv")
    monkeypatch.setattr(config, "PREDICTION_THRESHOLD", .5)
    joblib.dump(trained, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps({
        "winner": "XGBoost", "models": {"XGBoost": {"CV AP": .65}}}))
    with TestClient(app) as test_client:
        yield test_client


def test_ready_and_metrics(client):
    assert client.get("/health").json() == {
        "status": "ready", "model": "XGBoost", "metrics_available": True}
    assert client.get("/metrics").json()["models"]["XGBoost"]["CV AP"] == .65
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_single_and_batch_use_exported_calibrator(client, trained, monkeypatch):
    def no_reload(*args):
        pytest.fail("Request tried to reload the model")
    monkeypatch.setattr(joblib, "load", no_reload)
    rows = [EXAMPLE, {**EXAMPLE, "customerID": "demo-002", "tenure": 55}]
    expected = score(*trained, pd.DataFrame(rows))
    batch = client.post("/predict-batch", json=rows).json()
    assert [r["customerID"] for r in batch] == ["demo-001", "demo-002"]
    assert [r["probability"] for r in batch] == pytest.approx(expected)
    assert client.post("/predict", json=EXAMPLE).json() == batch[0]
    assert batch[0]["flagged"] == (expected[0] >= .5)


@pytest.mark.parametrize("changes", [
    {"tenure": -1}, {"MonthlyCharges": "free"}, {"Contract": "Other"},
    {"Churn": "Yes"}, {"InternetService": "No"}, {"PhoneService": "No"},
])
def test_invalid_profile(client, changes):
    assert client.post("/predict", json={**EXAMPLE, **changes}).status_code == 422


def test_batch_limits(client):
    for rows in ([], [EXAMPLE] * 1001):
        assert client.post("/predict-batch", json=rows).status_code == 422


def test_missing_export(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/metrics").status_code == 503
        assert "src.campaign" in client.post("/predict", json=EXAMPLE).json()["detail"]
