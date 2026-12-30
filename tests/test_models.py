import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src import campaign
from src.campaign import compare, score, split_data


def test_planner_uses_cv_winner_and_reproduces_scores(monkeypatch):
    _, validation, test, target = split_data()
    calibrate = campaign.calibrate

    def check_validation(logits, labels, **kwargs):
        assert labels.equals(target.loc[validation.index])
        assert labels.index.intersection(test.index).empty
        return calibrate(logits, labels, **kwargs)

    monkeypatch.setattr(campaign, "calibrate", check_validation)
    winner, selected, rows, reports, scores, y = compare()
    assert len(reports) == 3
    assert reports[winner]["CV AP"] == max(r["CV AP"] for r in reports.values())
    assert rows.index.equals(y.index)
    assert "Churn" not in rows
    np.testing.assert_allclose(score(*selected, rows), scores[winner])
    assert selected[1].f1_threshold_ == reports[winner]["F1 threshold"]
    for name, p in scores.items():
        assert len(p) == len(y)
        assert ((p >= 0) & (p <= 1)).all()
        report = reports[name]
        flags = p >= report["F1 threshold"]
        precision, recall, f1, _ = precision_recall_fscore_support(y, flags, average="binary")
        assert report["Test precision"] == precision
        assert report["Test recall"] == recall
        assert report["Test F1"] == f1
        assert report["Test accuracy"] == accuracy_score(y, flags)
