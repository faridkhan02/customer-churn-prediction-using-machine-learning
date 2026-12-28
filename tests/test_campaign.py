import numpy as np
import pandas as pd
from src.campaign import plan


def test_priority():
    rows = pd.DataFrame(dict(customerID=list("abc"), MonthlyCharges=[10, 100, 1], Contract="One year"))
    p = np.array([.9, .5, .1])
    result = plan(rows, p, 1, .2, 6, .5, 2)
    assert result.customerID.tolist() == ["b"]
    assert result["Estimated net"].iloc[0] == 28
    assert plan(rows, p, 3, 0, 6, .5, 2).empty


def test_no_label_or_identifier_leakage():
    from src.features import RAW_COLUMNS
    assert {"Churn", "customerID"}.isdisjoint(RAW_COLUMNS)
