"""Public JSON formats for the churn service."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]
EXAMPLE = {
    "customerID": "demo-001", "tenure": 3, "MonthlyCharges": 85.0,
    "TotalCharges": 255.0, "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "TechSupport": "No", "Partner": "No",
    "Dependents": "No", "PaperlessBilling": "Yes", "PhoneService": "Yes",
    "MultipleLines": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No",
}


class Customer(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False,
        json_schema_extra={"examples": [EXAMPLE]},
    )
    customerID: str | None = Field(default=None, min_length=1, max_length=128)
    tenure: int = Field(ge=0, le=1200, description="Completed months of service")
    MonthlyCharges: float = Field(ge=0, le=1e9)
    TotalCharges: float = Field(ge=0, le=1e12)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    TechSupport: InternetOption
    Partner: YesNo
    Dependents: YesNo
    PaperlessBilling: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption

    @model_validator(mode="after")
    def check_services(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines must agree with PhoneService")
        options = (self.OnlineSecurity, self.TechSupport, self.OnlineBackup,
                   self.DeviceProtection, self.StreamingTV, self.StreamingMovies)
        if any((x == "No internet service") != (self.InternetService == "No")
               for x in options):
            raise ValueError("Internet options must agree with InternetService")
        return self


class Prediction(BaseModel):
    customerID: str | None
    model: str
    probability: float = Field(ge=0, le=1, description="Calibrated probability of churn")
    threshold: float
    flagged: bool


class Metrics(BaseModel):
    winner: str
    models: dict[str, dict[str, int | float | str]]


class Health(BaseModel):
    status: Literal["ready"]
    model: str
    metrics_available: bool


class Explanation(BaseModel):
    prediction: Prediction
    units: str
    baseline: float
    contributions: dict[str, float]
    remaining_impact: float


class Recommendation(BaseModel):
    prediction: Prediction
    signals: list[str]
    guidance: list[str]
    draft: str | None
    draft_status: Literal["local", "unavailable", "generated"]
