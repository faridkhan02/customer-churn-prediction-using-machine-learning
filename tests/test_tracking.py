from types import SimpleNamespace
import json

import joblib
import pytest

mlflow = pytest.importorskip("mlflow")
from src import config
from src.tracking import experiment


def test_nested_tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", (tmp_path / "runs").as_uri())
    monkeypatch.setattr(config, "MLFLOW_EXPERIMENT_NAME", "test-comparison")
    search = SimpleNamespace(best_params_={"depth": 2}, cv_results_={
        "params": [{"depth": 2}], "mean_test_score": [.6], "std_test_score": [.01]})
    with experiment() as log:
        parent = mlflow.active_run().info.run_id
        log("example", True, search, ("pipeline", "calibrator"), {"CV AP": .6})
    client = mlflow.MlflowClient()
    runs = client.search_runs([client.get_run(parent).info.experiment_id],
                              f"tags.mlflow.parentRunId = '{parent}'")
    child, = runs
    assert child.data.metrics["CV AP"] == .6
    assert child.data.params["depth"] == "2"
    assert child.data.tags["selected"] == "true"
    path = client.download_artifacts(child.info.run_id, "pipeline.joblib")
    assert joblib.load(path) == ("pipeline", "calibrator")
    with open(client.download_artifacts(child.info.run_id, "grid.json")) as f:
        assert json.load(f)[0]["mean_ap"] == .6
