from urllib.request import urlopen
import hashlib
import pandas as pd

from src.config import DATA_PATH as DATA
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DIGEST = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def load_data():
    if not DATA.exists():
        with urlopen(URL, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != DIGEST:
            raise ValueError("IBM dataset changed. Review the new version before training.")
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_bytes(content)
    frame = pd.read_csv(DATA)
    if not frame.customerID.is_unique or not frame.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Check customer IDs and churn labels")
    frame["TotalCharges"] = pd.to_numeric(frame.TotalCharges.replace(r"^\s*$", 0, regex=True))
    return frame


if __name__ == "__main__":
    data = load_data()
    print(pd.crosstab(data.Contract, data.Churn, normalize="index"))
