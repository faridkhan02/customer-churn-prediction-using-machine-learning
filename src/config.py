"""Application defaults. Process variables override the project .env file."""
import logging
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
_local = dotenv_values(ROOT / ".env", interpolate=False)


def setting(name, default):
    value = os.getenv(name, _local.get(name, default))
    if value is None or not str(value).strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def number(name, default, low, high):
    try:
        value = type(default)(setting(name, default))
    except ValueError:
        raise ValueError(f"{name} must be a valid {type(default).__name__}") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


APP_NAME = setting("APP_NAME", "Customer Churn Prediction")
DATA_PATH = ROOT / Path(setting("DATA_PATH", "telco.csv")).expanduser()
if DATA_PATH.suffix.lower() != ".csv":
    raise ValueError("DATA_PATH must point to a CSV file")

RANDOM_STATE = number("RANDOM_STATE", 42, 0, 2**32 - 1)
TEST_SIZE = number("TEST_SIZE", 0.20, 0.01, 0.9)
VALIDATION_SIZE = number("VALIDATION_SIZE", 0.20, 0.01, 0.9)
if TEST_SIZE + VALIDATION_SIZE > 0.95:
    raise ValueError("TEST_SIZE and VALIDATION_SIZE must leave at least 5% for training")
CV_FOLDS = number("CV_FOLDS", 5, 2, 20)
# An explicit numeric API override, including zero, takes priority over the model.
PREDICTION_THRESHOLD = (
    None if setting("PREDICTION_THRESHOLD", "auto").strip().lower() == "auto"
    else number("PREDICTION_THRESHOLD", 0.50, 0, 1)
)

MAX_CONTACTS = number("MAX_CONTACTS", 100, 1, 100000)
CONTACT_COST = number("CONTACT_COST", 10.0, 0, 10000)
SAVE_RATE = number("SAVE_RATE", 0.20, 0, 1)
RETENTION_MONTHS = number("RETENTION_MONTHS", 6, 1, 24)
GROSS_MARGIN = number("GROSS_MARGIN", 0.60, 0, 1)

MODEL_PATH = ROOT / setting("MODEL_PATH", "models/churn_model.joblib")
METRICS_PATH = ROOT / setting("METRICS_PATH", "models/metrics.json")
if MODEL_PATH.suffix != ".joblib" or METRICS_PATH.suffix != ".json":
    raise ValueError("Use .joblib for MODEL_PATH and .json for METRICS_PATH")
COST_MISSED_CHURNER = number("COST_MISSED_CHURNER", 500.0, 0, 1e6)
COST_WASTED_OFFER = number("COST_WASTED_OFFER", 100.0, 0, 1e6)
LOG_LEVEL = setting("LOG_LEVEL", "INFO").upper()
log = logging.getLogger("churn")
log.setLevel(LOG_LEVEL)
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.propagate = False

_flag = setting("ENABLE_SHAP", "true").lower()
if _flag not in ("true", "false"):
    raise ValueError("ENABLE_SHAP must be true or false")
ENABLE_SHAP = _flag == "true"
SHAP_TOP_FEATURES = number("SHAP_TOP_FEATURES", 10, 1, 25)


def enabled(name, default):
    value = setting(name, default).lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"


ADVANCED_FEATURES = enabled("ADVANCED_FEATURES", "false")
PUBLIC_DEMO = enabled("PUBLIC_DEMO", "false")
ENABLE_RAG = enabled("ENABLE_RAG", "true")
KNOWLEDGE_BASE_PATH = ROOT / setting("KNOWLEDGE_BASE_PATH", "data/knowledge")
TOP_K = number("TOP_K", 3, 1, 10)
ENABLE_GENAI = not PUBLIC_DEMO and enabled("ENABLE_GENAI", "false")
LLM_PROVIDER = setting("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = setting("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = (os.getenv("GROQ_API_KEY", _local.get("GROQ_API_KEY")) or "").strip()

MLFLOW_TRACKING_URI = setting("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
if MLFLOW_TRACKING_URI == "sqlite:///mlflow.db":
    MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT_NAME = setting("MLFLOW_EXPERIMENT_NAME", "customer-churn-prediction")

API_HOST = setting("API_HOST", "127.0.0.1")
API_PORT = number("API_PORT", 8000, 1, 65535)
API_URL = setting("API_URL", f"http://{API_HOST}:{API_PORT}").rstrip("/")
