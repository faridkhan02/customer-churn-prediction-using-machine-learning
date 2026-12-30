"""Group encoded SHAP values by the fields used by the fitted model."""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.features import RAW_COLUMNS


def explain(model, rows):
    prep, estimator = model.steps[0][1], model.steps[1][1]
    x = prep.transform(rows[RAW_COLUMNS])
    if hasattr(x, "toarray"):
        x = x.toarray()
    if isinstance(estimator, LogisticRegression):
        reference = getattr(model, "shap_reference_", None)
        if reference is None and len(x) == 1:
            raise ValueError("Re-export logistic regression with a SHAP training reference")
        explainer = shap.LinearExplainer(estimator, x if reference is None else reference)
    else:
        explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(x)
    forest = isinstance(estimator, RandomForestClassifier)
    if forest:
        values = values[:, :, 1]
    base = float(np.asarray(explainer.expected_value).reshape(-1)[-1])
    # The advanced preprocessor derives fields before the same numeric and one-hot encoding.
    encoder = prep.named_steps["encode"] if isinstance(prep, Pipeline) else prep
    numeric = encoder.named_transformers_["continuous"].feature_names_in_
    categorical = encoder.named_transformers_["subscriptions"]
    fields = [*numeric, *categorical.feature_names_in_]
    widths = [1] * len(numeric) + [len(group) for group in categorical.categories_]
    grouped = np.add.reduceat(values, np.cumsum([0] + widths[:-1]), axis=1)
    return pd.DataFrame(grouped, columns=fields, index=rows.index), base, (
        "uncalibrated probability" if forest else "log-odds")
