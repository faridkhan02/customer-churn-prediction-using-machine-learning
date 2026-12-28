"""Local campaign planning using the logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
from src.data import load_data
from src.features import RAW_COLUMNS, build_preprocessor


def fit():
    data = load_data()
    target = data.Churn.eq("Yes")
    def split(rows, size):
        return train_test_split(rows, test_size=size, random_state=SEED,
                                stratify=target.loc[rows.index])

    dev, test = split(data, .2)
    train, val = split(dev, .25)
    pipe = Pipeline([("prep", build_preprocessor()),
                     ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
    search = GridSearchCV(pipe, {"model__C": [.01, .03, .1, .3, 1, 3, 10]},
                          scoring="average_precision",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    search.fit(train[RAW_COLUMNS], target.loc[train.index])
    model = search.best_estimator_
    calibration = LogisticRegression().fit(
        model.decision_function(val[RAW_COLUMNS]).reshape(-1, 1), target.loc[val.index])
    y = target.loc[test.index]
    raw = model.predict_proba(test[RAW_COLUMNS])[:, 1]
    p = score(model, calibration, test)
    report = {"ROC AUC": roc_auc_score(y, p), "Average precision": average_precision_score(y, p),
              "Uncalibrated Brier": brier_score_loss(y, raw), "Calibrated Brier": brier_score_loss(y, p),
              "Top 100 churners": int(y.iloc[np.argsort(-p)[:100]].sum()),
              "Test customers": len(test)}
    return model, calibration, test.drop(columns="Churn"), report


def score(model, calibration, rows):
    logits = model.decision_function(rows[RAW_COLUMNS])
    return calibration.predict_proba(logits.reshape(-1, 1))[:, 1]


def plan(rows, probabilities, limit, save_rate, months, margin, cost):
    result = rows[["customerID", "Contract", "MonthlyCharges"]].copy()
    result["Churn risk"] = probabilities
    result["Estimated net"] = probabilities * result.MonthlyCharges * months * margin * save_rate - cost
    return result[result["Estimated net"] > 0].nlargest(limit, "Estimated net")


if __name__ == "__main__":
    print(fit()[-1])
