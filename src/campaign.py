"""Compare churn classifiers and plan outreach."""
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from scipy.special import logit
from threadpoolctl import threadpool_limits
import json
import joblib
from src import config
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE as SEED, TEST_SIZE, VALIDATION_SIZE, CV_FOLDS
from src.data import load_data
from src.features import DERIVED_COLUMNS, RAW_COLUMNS, build_preprocessor
from src.thresholds import calibrate


def candidates():
    return {
        "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=2000),
                                {"model__C": [.01, .03, .1, .3, 1, 3, 10]}),
        "Random forest": (RandomForestClassifier(random_state=SEED, class_weight="balanced"),
                          {"model__max_depth": [6, 12], "model__min_samples_leaf": [3, 12]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, learning_rate=.07),
                    {"model__max_depth": [2, 4], "model__n_estimators": [60, 120]})
    }


def logits(model, rows):
    raw = model.predict_proba(rows[RAW_COLUMNS])[:, 1]
    return logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def compare(record=None):
    with threadpool_limits(limits=1):
        return _compare(record)


def split_data():
    data = load_data()
    target = data.Churn.eq("Yes")
    def split(rows, size):
        return train_test_split(rows, test_size=size, random_state=SEED,
                                stratify=target.loc[rows.index])

    dev, test = split(data, TEST_SIZE)
    train, val = split(dev, VALIDATION_SIZE / (1 - TEST_SIZE))
    return train, val, test, target


def _search(train, labels, advanced):
    searches = {}
    folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    for name, (classifier, grid) in candidates().items():
        pipe = Pipeline([("prep", build_preprocessor(advanced)), ("model", classifier)])
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=folds, error_score="raise")
        searches[name] = search.fit(train[RAW_COLUMNS], labels)
    return searches


def feature_scores(advanced):
    """Compare preprocessing on training folds without scoring validation or test rows."""
    train, _, _, target = split_data()
    with threadpool_limits(limits=1):
        searches = _search(train, target.loc[train.index], advanced)
    return {name: search.best_score_ for name, search in searches.items()}


def feature_comparison(baseline, advanced):
    table = pd.DataFrame({"Original AP": baseline, "Advanced AP": advanced})
    table["AP change"] = table["Advanced AP"] - table["Original AP"]
    return table.sort_values("Original AP", ascending=False)


def _compare(record):
    train, val, test, target = split_data()
    searches = _search(train, target.loc[train.index], config.ADVANCED_FEATURES)

    winner = max(searches, key=lambda name: searches[name].best_score_)
    reports, probabilities = {}, {}
    y = target.loc[test.index]
    for name, search in searches.items():
        model = search.best_estimator_
        if isinstance(model[-1], LogisticRegression):
            # A fixed reference lets the API explain even a single row. Save
            # only the mean encoded vector, never the individual training rows.
            encoded = model[0].transform(train[RAW_COLUMNS])
            model.shap_reference_ = np.asarray(encoded.mean(axis=0)).reshape(1, -1)
        calibration, validation_f1 = calibrate(
            logits(model, val), target.loc[val.index], folds=CV_FOLDS, seed=SEED
        )
        if name == winner:
            selected = model, calibration
        raw = model.predict_proba(test[RAW_COLUMNS])[:, 1]
        p = probabilities[name] = score(model, calibration, test)
        flags = p >= calibration.f1_threshold_
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, flags, average="binary", zero_division=0
        )
        reports[name] = {
            "CV AP": search.best_score_,
            "Derived features": len(DERIVED_COLUMNS) if config.ADVANCED_FEATURES else 0,
            "F1 threshold": calibration.f1_threshold_,
            "Validation F1": validation_f1,
            "Test precision": precision,
            "Test recall": recall,
            "Test F1": f1,
            "Test accuracy": accuracy_score(y, flags),
            "ROC AUC": roc_auc_score(y, p),
            "Test AP": average_precision_score(y, p),
            "Uncalibrated Brier": brier_score_loss(y, raw),
            "Calibrated Brier": brier_score_loss(y, p),
            "Top 100 churners": int(y.iloc[np.argsort(-p, kind="stable")[:100]].sum()),
            "Settings": str({k.removeprefix("model__"): v for k, v in search.best_params_.items()})
        }
        if record is not None:
            record(name, name == winner, search, (model, calibration), reports[name])
    config.log.info("Selected %s using %d folds", winner, CV_FOLDS)
    return winner, selected, test.drop(columns="Churn"), reports, probabilities, y


def fit():
    winner, selected, rows, reports, _, _ = compare()
    return *selected, rows, {"Model": winner, **reports[winner]}


def score(model, calibration, rows):
    return calibration.predict_proba(logits(model, rows))[:, 1]


def plan(rows, probabilities, limit, save_rate, months, margin, cost):
    result = rows[["customerID", "Contract", "MonthlyCharges"]].copy()
    result["Churn risk"] = probabilities
    result["Estimated net"] = probabilities * result.MonthlyCharges * months * margin * save_rate - cost
    return result[result["Estimated net"] > 0].nlargest(limit, "Estimated net")


def export(record=None):
    name, selected, _, reports, _, _ = compare(record)
    for path in (config.MODEL_PATH, config.METRICS_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps({"winner": name, "models": reports}, indent=2))
    config.log.info("Saved model and metrics")
    print(pd.DataFrame(reports).T.sort_values("CV AP", ascending=False).to_string())

    return name, reports


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--track", action="store_true", help="Record this comparison in MLflow")
    action.add_argument("--compare-features", action="store_true",
                        help="Compare feature sets on training folds without exporting a model")
    args = parser.parse_args()
    if args.compare_features:
        print(feature_comparison(feature_scores(False), feature_scores(True)).round(5).to_string())
    elif args.track:
        from src.tracking import experiment, mlflow
        with experiment() as record:
            winner, reports = export(record)
            mlflow.set_tag("winner", winner)
            mlflow.log_metric("winning_cv_ap", reports[winner]["CV AP"])
            mlflow.log_artifact(str(config.METRICS_PATH))
    else:
        export()
