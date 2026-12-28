"""Optional MLflow logging for explicit training runs."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import mlflow
from src import config


def log_candidate(name, selected, search, bundle, report):
    with mlflow.start_run(run_name=name, nested=True):
        mlflow.set_tag("selected", str(selected).lower())
        mlflow.log_params(search.best_params_)
        mlflow.log_metrics({key: float(value) for key, value in report.items()
                            if key != "Settings"})
        results = search.cv_results_
        mlflow.log_dict([{"params": params, "mean_ap": float(mean), "std_ap": float(std)}
                         for params, mean, std in zip(results["params"],
                                                     results["mean_test_score"],
                                                     results["std_test_score"])], "grid.json")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline.joblib"
            joblib.dump(bundle, path)
            mlflow.log_artifact(str(path))


@contextmanager
def experiment():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="Churn comparison") as run:
        config.log.info("MLflow comparison %s", run.info.run_id)
        mlflow.log_params({"seed": config.RANDOM_STATE, "folds": config.CV_FOLDS,
                           "test_fraction": config.TEST_SIZE,
                           "validation_fraction": config.VALIDATION_SIZE,
                           "selection": "mean CV average precision"})
        yield log_candidate
