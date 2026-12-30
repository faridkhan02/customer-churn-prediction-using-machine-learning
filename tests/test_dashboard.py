from unittest.mock import Mock

from src import config, dashboard


def test_cached_reports_refresh_after_training_changes(monkeypatch):
    compare = Mock(side_effect=["old report", "new report", "advanced report"])
    scores = Mock(side_effect=[{"AP": .65}, {"AP": .67}])
    monkeypatch.setattr(dashboard, "compare", compare)
    monkeypatch.setattr(dashboard, "feature_scores", scores)
    monkeypatch.setattr(config, "ADVANCED_FEATURES", False)
    dashboard._train.clear()
    dashboard._feature_scores.clear()
    try:
        assert dashboard.train() == dashboard.train() == "old report"
        assert dashboard.alternative_scores(True) == {"AP": .65}
        # Simulate a new campaign.py implementation in a long-running Streamlit worker.
        key = dashboard.training_key
        monkeypatch.setattr(dashboard, "training_key", lambda: ("updated", *key()[1:]))
        assert dashboard.train() == "new report"
        assert dashboard.alternative_scores(True) == {"AP": .67}
        monkeypatch.setattr(config, "ADVANCED_FEATURES", True)
        assert dashboard.train() == "advanced report"
    finally:
        dashboard._train.clear()
        dashboard._feature_scores.clear()
