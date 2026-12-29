FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 churn \
    && install -d -o churn -g churn /app/state
COPY requirements*.txt ./
# Use CPU wheels on x86 Linux to keep CUDA libraries out of this image.
RUN --mount=type=secret,id=ca_bundle \
    --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/uv \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle SSL_CERT_FILE=/run/secrets/ca_bundle; fi; \
    if [ "$(uname -m)" = x86_64 ]; then sed -i 's/^xgboost==/xgboost-cpu==/' requirements.txt; fi \
    && pip install --timeout 300 --retries 5 uv==0.9.18 \
    && UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=3 \
       uv pip install --system --link-mode=copy -r requirements.txt -r requirements-api.txt -r requirements-tracking.txt \
    && pip check
# .dockerignore limits the context to application files.
COPY . .
ENV DATA_PATH=/app/state/telco.csv MODEL_PATH=/app/state/churn_model.joblib \
    METRICS_PATH=/app/state/metrics.json MLFLOW_TRACKING_URI=sqlite:////app/state/mlflow.db
USER churn
CMD ["streamlit", "run", "planner.py", "--server.address=0.0.0.0", "--server.headless=true"]
