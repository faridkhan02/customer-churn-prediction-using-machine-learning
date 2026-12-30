import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.thresholds import calibrate, select_f1_threshold


def test_threshold_includes_equal_probability_and_prefers_highest_tie():
    # Any threshold in (0.20, 0.39] separates the classes.
    assert select_f1_threshold([0, 1, 0, 1], [.20, .39, .10, .83]) == (.39, 1.)


def test_grid_matches_independent_f1_scores():
    y = np.array([1, 0, 0, 1, 0, 1, 0, 1])
    p = np.array([.04, .33, .64, .49, .02, 1., .62, .86])
    expected = max((f1_score(y, p >= t / 100), t / 100) for t in range(101))
    cutoff, score = select_f1_threshold(y, p)
    assert (score, cutoff) == pytest.approx(expected)


def test_calibration_supports_small_validation_folds_and_rejects_singleton_class():
    logits = np.arange(6).reshape(-1, 1)
    model, f1 = calibrate(logits, [0, 0, 1, 0, 1, 0], folds=5, seed=42)
    assert 0 <= model.f1_threshold_ <= 1
    assert 0 < f1 <= 1
    with pytest.raises(ValueError, match="each class"):
        calibrate(logits, [0, 0, 0, 0, 1, 0], folds=5, seed=42)
