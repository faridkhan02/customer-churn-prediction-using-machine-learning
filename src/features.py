"""Raw customer contract and deterministic, row-level Telco features."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = """Contract PaymentMethod InternetService OnlineSecurity TechSupport
Partner Dependents PaperlessBilling PhoneService MultipleLines OnlineBackup
DeviceProtection StreamingTV StreamingMovies""".split()
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_COLUMNS = NUMBERS + CATEGORICAL

DERIVED_NUMBERS = ["AverageMonthlySpend", "MonthlyChargeDifference", "TotalServices",
                   "SupportServiceCount", "IsNewCustomer", "AutoPayment"]
DERIVED_CATEGORIES = ["TenureGroup", "ContractInternetInteraction"]
DERIVED_COLUMNS = DERIVED_NUMBERS + DERIVED_CATEGORIES
SUPPORT = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
OTHER_SERVICES = ["PhoneService", "MultipleLines", "StreamingTV", "StreamingMovies"]


def tenure_group(months):
    return pd.cut(months, [-1, 6, 12, 24, 48, float("inf")],
                  labels=["0–6", "7–12", "13–24", "25–48", "49+"])


def engineer_features(rows):
    """Recompute features from the 17 inputs, ignoring labels and any supplied derived values."""
    data = rows[RAW_COLUMNS].copy()
    months = data["tenure"]
    monthly = data["MonthlyCharges"]
    # Without a completed month, use the current bill and a neutral difference.
    average = data["TotalCharges"].div(months.where(months > 0)).fillna(monthly)
    support = data[SUPPORT].eq("Yes").sum(axis=1)
    internet = data["InternetService"].isin(["DSL", "Fiber optic"])
    data["AverageMonthlySpend"] = average
    data["MonthlyChargeDifference"] = monthly - average
    data["TotalServices"] = support + data[OTHER_SERVICES].eq("Yes").sum(axis=1) + internet
    data["SupportServiceCount"] = support
    data["IsNewCustomer"] = months.le(6).astype(int)
    data["AutoPayment"] = data["PaymentMethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)
    data["TenureGroup"] = tenure_group(months)
    data["ContractInternetInteraction"] = data["Contract"].str.cat(data["InternetService"], sep=" / ")
    return data


def build_preprocessor(advanced=False):
    numbers = NUMBERS + DERIVED_NUMBERS if advanced else NUMBERS
    categories = CATEGORICAL + DERIVED_CATEGORIES if advanced else CATEGORICAL
    encoder = ColumnTransformer([
        ("continuous", StandardScaler(), numbers),
        ("subscriptions", OneHotEncoder(handle_unknown="ignore"), categories)
    ])
    if not advanced:
        return encoder
    return Pipeline([("derive", FunctionTransformer(engineer_features)), ("encode", encoder)])
