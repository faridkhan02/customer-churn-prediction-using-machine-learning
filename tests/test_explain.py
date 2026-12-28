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


def test_single_customer_uses_training_reference(monkeypatch):
    from src import campaign
    monkeypatch.setattr(campaign, "load_data", lambda: load_data().head(150))
    monkeypatch.setattr(campaign, "CV_FOLDS", 2)
    monkeypatch.setattr(campaign, "candidates", lambda: {
        "LR": (candidates()["Logistic regression"][0], {"model__C": [1.]})})
    _, (model, _), rows, *_ = campaign.compare()
    alone, base, _ = explain(model, rows.head(1))
    together, other_base, _ = explain(model, rows)
    assert alone.abs().values.sum() > 0
    assert base == other_base
    np.testing.assert_allclose(alone, together.iloc[:1])
