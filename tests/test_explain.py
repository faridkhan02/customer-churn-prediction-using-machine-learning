import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from src.campaign import candidates
from src.data import load_data
from src.explain import explain
from src.features import RAW_COLUMNS, build_preprocessor


@pytest.mark.parametrize("name", list(candidates()))
def test_grouped_scores_reconstruct_prediction(name):
    rows = load_data().head(100)
    estimator = candidates()[name][0]
    model = make_pipeline(build_preprocessor(), estimator)
    model.fit(rows[RAW_COLUMNS], rows.Churn.eq("Yes"))
    effects, base, units = explain(model, rows)
    raw = base + effects.sum(axis=1)
    if units == "log-odds":
        raw = 1 / (1 + np.exp(-raw))
    np.testing.assert_allclose(raw, model.predict_proba(rows[RAW_COLUMNS])[:, 1], atol=1e-5)
