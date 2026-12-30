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
from src.features import DERIVED_COLUMNS, RAW_COLUMNS, build_preprocessor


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


def test_advanced_export_scores_raw_profiles_even_when_local_flag_is_off(tmp_path, monkeypatch):
    data = load_data().head(160)
    model = Pipeline([("prep", build_preprocessor(advanced=True)),
                      ("model", candidates()["XGBoost"][0].set_params(n_estimators=5))])
    model.fit(data[RAW_COLUMNS], data.Churn.eq("Yes"))
    calibration = LogisticRegression().fit(logits(model, data), data.Churn.eq("Yes"))
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "advanced.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "unavailable.json")
    monkeypatch.setattr(config, "ADVANCED_FEATURES", False)
    monkeypatch.setattr(config, "ENABLE_SHAP", True)
    monkeypatch.setattr(config, "SHAP_TOP_FEATURES", len(RAW_COLUMNS + DERIVED_COLUMNS))
    joblib.dump((model, calibration), config.MODEL_PATH)
    with TestClient(app) as client:
        result = client.post("/explain", json=EXAMPLE)
        assert result.status_code == 200
        assert set(result.json()["contributions"]) == set(RAW_COLUMNS + DERIVED_COLUMNS)
        assert result.json()["prediction"] == client.post("/predict", json=EXAMPLE).json()


def test_auto_cutoff_and_numeric_override(client, monkeypatch):
    monkeypatch.setattr(config, "PREDICTION_THRESHOLD", None)
    # Old two-part exports have no tuned threshold.
    assert client.post("/predict", json=EXAMPLE).json()["threshold"] == .5
    monkeypatch.setattr(app.state.predictor.calibrator, "f1_threshold_", .39, raising=False)
    result = client.post("/predict-batch", json=[EXAMPLE]).json()[0]
    assert result["threshold"] == .39
    assert result["flagged"] == (result["probability"] >= .39)
    monkeypatch.setattr(config, "PREDICTION_THRESHOLD", 0.)
    assert client.post("/predict", json=EXAMPLE).json()["threshold"] == 0.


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


def test_shap_reconstructs_raw_score(client, trained, monkeypatch):
    from scipy.special import expit
    monkeypatch.setattr(config, "ENABLE_SHAP", True)
    monkeypatch.setattr(config, "SHAP_TOP_FEATURES", 3)
    result = client.post("/explain", json=EXAMPLE).json()
    assert result["prediction"] == client.post("/predict", json=EXAMPLE).json()
    assert result["units"] == "log-odds"
    assert len(result["contributions"]) == 3
    total = result["baseline"] + sum(result["contributions"].values()) + result["remaining_impact"]
    raw = trained[0].predict_proba(pd.DataFrame([EXAMPLE])[RAW_COLUMNS])[0, 1]
    assert expit(total) == pytest.approx(raw, abs=1e-5)


def test_recommendation_requires_opt_in(client, monkeypatch):
    from unittest.mock import Mock
    from src import advisor
    monkeypatch.setattr(config, "ENABLE_RAG", True)
    monkeypatch.setattr(config, "KNOWLEDGE_BASE_PATH", config.ROOT / "data/knowledge")
    mock = Mock(return_value="Check the bill [1]")
    monkeypatch.setattr(advisor, "draft", mock)
    path = "/recommend?focus=Billing%20review"
    local = client.post(path, json=EXAMPLE).json()
    assert local["draft_status"] == "local"
    assert local["guidance"][0].startswith("Billing review")
    mock.assert_not_called()
    generated = client.post(path + "&use_groq=true", json=EXAMPLE).json()
    assert generated["draft_status"] == "generated"
    prompt = mock.call_args.args[0]
    assert EXAMPLE["customerID"] not in prompt
    assert "255.0" not in prompt
    mock.return_value = None
    fallback = client.post(path + "&use_groq=true", json=EXAMPLE).json()
    assert fallback["draft_status"] == "unavailable"
    assert fallback["guidance"] == local["guidance"]


def test_optional_features_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "ENABLE_RAG", False)
    monkeypatch.setattr(config, "ENABLE_SHAP", False)
    for path in ("/explain", "/recommend"):
        assert client.post(path, json=EXAMPLE).status_code == 503
    assert client.post("/predict", json=EXAMPLE).status_code == 200
