"""Pick a classification cutoff without using any test outcomes."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def select_f1_threshold(labels, probabilities):
    """Maximize churn-class F1 on the dashboard's 1% grid, preferring fewer flags on ties."""
    churn = np.asarray(labels, dtype=bool)
    if not churn.any():
        raise ValueError("Threshold selection needs examples of churn.")
    thresholds = np.arange(100, -1, -1) / 100
    flagged = np.asarray(probabilities)[:, None] >= thresholds
    true_positives = flagged[churn].sum(axis=0)
    f1 = 2 * true_positives / (flagged.sum(axis=0) + churn.sum())
    best = f1.argmax()
    return float(thresholds[best]), float(f1[best])


def calibrate(validation_logits, labels, *, folds, seed):
    """Choose a cutoff on out-of-fold validation scores, then refit on all validation rows."""
    minority = int(np.bincount(np.asarray(labels, dtype=int), minlength=2).min())
    if minority < 2:
        raise ValueError("Threshold tuning needs at least two validation customers in each class.")
    cv = StratifiedKFold(min(folds, minority), shuffle=True, random_state=seed)
    calibrator = LogisticRegression()
    probabilities = cross_val_predict(
        calibrator, validation_logits, labels, cv=cv, method="predict_proba"
    )[:, 1]
    threshold, validation_f1 = select_f1_threshold(labels, probabilities)
    calibrator.fit(validation_logits, labels)
    # Keep the threshold with its own calibrator in the existing two-part model export.
    calibrator.f1_threshold_ = threshold
    return calibrator, validation_f1
