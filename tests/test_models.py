import numpy as np
from src.campaign import compare, score


def test_planner_uses_cv_winner_and_reproduces_scores():
    winner, selected, rows, reports, scores, y = compare()
    assert len(reports) == 3
    assert reports[winner]["CV AP"] == max(r["CV AP"] for r in reports.values())
    assert rows.index.equals(y.index)
    assert "Churn" not in rows
    np.testing.assert_allclose(score(*selected, rows), scores[winner])
    for p in scores.values():
        assert len(p) == len(y)
        assert ((p >= 0) & (p <= 1)).all()
