"""Keep cached models and explanations aligned with the training pipeline."""
from hashlib import sha256
from pathlib import Path

import streamlit as st
from src import config
from src.campaign import compare, feature_scores


def training_key():
    # Streamlit hashes the decorated function, but changes to helpers such as
    # _compare or engineer_features can otherwise leave an old report in memory.
    code = sha256()
    for module in ("campaign", "config", "data", "features", "thresholds", "explain"):
        code.update(Path(__file__).with_name(f"{module}.py").read_bytes())
    return (code.hexdigest(), str(config.DATA_PATH), config.RANDOM_STATE, config.CV_FOLDS,
            config.TEST_SIZE, config.VALIDATION_SIZE, config.ADVANCED_FEATURES)


@st.cache_resource(max_entries=1, show_spinner="Comparing three models with cross-validation…")
def _train(key):
    return compare()


def train():
    return _train(training_key())


@st.cache_data(max_entries=2, show_spinner="Training the alternative feature set…")
def _feature_scores(key, advanced):
    return feature_scores(advanced)


def alternative_scores(advanced):
    return _feature_scores(training_key(), advanced)
