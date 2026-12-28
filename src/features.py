from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = """Contract PaymentMethod InternetService OnlineSecurity TechSupport
Partner Dependents PaperlessBilling PhoneService MultipleLines OnlineBackup
DeviceProtection StreamingTV StreamingMovies""".split()
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_COLUMNS = NUMBERS + CATEGORICAL


def build_preprocessor():
    return ColumnTransformer([
        ("continuous", StandardScaler(), NUMBERS),
        ("subscriptions", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
