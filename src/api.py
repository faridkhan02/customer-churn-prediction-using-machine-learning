"""Serve the last trusted local training export with python -m src.api."""
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import advisor, config
from src.api_schema import Customer, EXAMPLE, Explanation, Health, Metrics, Prediction, Recommendation
from src.campaign import candidates, score
from src.features import RAW_COLUMNS


@dataclass
class Predictor:
    name: str
    pipeline: Pipeline
    calibrator: LogisticRegression

    @classmethod
    def load(cls):
        pipeline, calibrator = joblib.load(config.MODEL_PATH)
        if list(pipeline.feature_names_in_) != RAW_COLUMNS:
            raise ValueError("Unexpected model inputs")
        name = next(label for label, (estimator, _) in candidates().items()
                    if isinstance(pipeline[-1], type(estimator)))
        predictor = cls(name, pipeline, calibrator)
        predictor.predict([Customer(**EXAMPLE)])  # Check compatibility before serving.
        return predictor

    def predict(self, customers: list[Customer]) -> list[Prediction]:
        frame = pd.DataFrame([c.model_dump() for c in customers])
        probabilities = score(self.pipeline, self.calibrator, frame)
        cutoff = config.PREDICTION_THRESHOLD
        if cutoff is None:
            # Models exported before threshold tuning used a fixed 50% cutoff.
            cutoff = getattr(self.calibrator, "f1_threshold_", 0.50)
        return [Prediction(customerID=c.customerID, model=self.name, probability=float(p),
                           threshold=cutoff, flagged=bool(p >= cutoff))
                for c, p in zip(customers, probabilities, strict=True)]


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = None
    app.state.report = None
    try:
        app.state.predictor = Predictor.load()
    except Exception:
        # Keep diagnostics and /docs reachable even after a bad or missing export.
        config.log.exception("Could not load the local model. Run python -m src.campaign")
    else:
        try:
            report = Metrics.model_validate_json(config.METRICS_PATH.read_bytes())
            if report.winner != app.state.predictor.name or report.winner not in report.models:
                raise ValueError("Metrics do not match the loaded classifier")
            app.state.report = report
        except (OSError, ValueError):
            config.log.warning("Training metrics missing or incompatible")
    yield


app = FastAPI(title=f"{config.APP_NAME} API", version="1.0.0", lifespan=lifespan,
              description="Use the examples below to test your saved model locally.")


def get_predictor(request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Model unavailable. Run python -m src.campaign and restart the API.")
    return predictor


Model = Annotated[Predictor, Depends(get_predictor)]


@app.get("/health")
def health(request: Request, model: Model) -> Health:
    """Check that the exported classifier and calibrator can score a customer."""
    return Health(status="ready", model=model.name,
                  metrics_available=request.app.state.report is not None)


@app.get("/metrics")
def metrics(request: Request) -> Metrics:
    """Read the comparison from the last training export."""
    report = request.app.state.report
    if report is None:
        raise HTTPException(503, "Export model and metrics together, then restart the API.")
    return report


@app.post("/predict")
def predict(customer: Customer, model: Model) -> Prediction:
    """Return calibrated churn risk and the decision at the configured threshold."""
    return model.predict([customer])[0]


@app.post("/predict-batch")
def predict_batch(customers: Annotated[list[Customer], Body(min_length=1, max_length=1000)],
                  model: Model) -> list[Prediction]:
    """Score 1 to 1,000 customers in request order."""
    return model.predict(customers)


@app.post("/explain")
def explain_customer(customer: Customer, model: Model) -> Explanation:
    """Explain the classifier before calibration. Effects are associations, not causes."""
    if not config.ENABLE_SHAP:
        raise HTTPException(503, "SHAP is disabled. Set ENABLE_SHAP=true and restart.")
    from src.explain import explain

    try:
        effects, base, units = explain(model.pipeline, pd.DataFrame([customer.model_dump()]))
    except ValueError as exc:
        raise HTTPException(503, "Cannot explain this model. Re-export and restart.") from exc
    values = effects.iloc[0]
    top = values.loc[values.abs().nlargest(config.SHAP_TOP_FEATURES).index]
    return Explanation(prediction=predict(customer, model), units=units, baseline=base,
                       contributions=top.to_dict(),
                       remaining_impact=float(values.drop(top.index).sum()))


@app.post("/recommend")
def recommend(customer: Customer, model: Model, focus: advisor.Focus = "General",
              use_groq: bool = False) -> Recommendation:
    """Return local guidance. Opt in with use_groq to send focus, tags and guidance to Groq."""
    if not config.ENABLE_RAG:
        raise HTTPException(503, "Guidance is disabled. Set ENABLE_RAG=true and restart.")
    tags = advisor.signals(customer)
    try:
        docs, _, context = advisor.guidance(tags, focus)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Cannot read the retention playbook.") from exc
    if not docs:
        raise HTTPException(404, "No matching playbook sections.")
    answer = advisor.draft(context) if use_groq else None
    status = "local"
    if use_groq:
        status = "generated" if answer else "unavailable"
    return Recommendation(prediction=predict(customer, model), signals=tags, guidance=docs,
                          draft=answer, draft_status=status)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
