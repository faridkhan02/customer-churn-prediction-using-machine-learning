import pandas as pd
import pytest

from src.api_schema import EXAMPLE
from src.uploads import COLUMNS, read_customers


def parse(records, sep=",", prefix=""):
    text = prefix + pd.DataFrame(records).to_csv(index=False, sep=sep)
    return read_customers(text.encode("utf-8-sig"), pd.DataFrame([EXAMPLE]))


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_upload_variants(sep):
    row = dict(EXAMPLE, Churn="No", Contract=" MONTH-TO-MONTH ")
    row.pop("customerID")
    row["Customer ID"] = "001"
    row["Monthly_Charges"] = row.pop("MonthlyCharges")
    row["Tenure in Months"] = row.pop("tenure")
    result = parse([row], sep, "sep=;\n" if sep == ";" else "")
    assert list(result.columns) == COLUMNS
    assert result.iloc[0].to_dict() == dict(EXAMPLE, customerID="001")


def test_wrong_dataset():
    with pytest.raises(ValueError, match="Missing columns: customerID, tenure"):
        parse([{"age": 20, "country": "India"}])


def test_duplicate():
    with pytest.raises(ValueError, match="Two columns match customerID"):
        parse([dict(EXAMPLE, customer_id="002")])
    with pytest.raises(ValueError, match="unique"):
        parse([EXAMPLE, EXAMPLE])


@pytest.mark.parametrize("name,value", [("customerID", "=1"), ("TotalCharges", ""),
                                        ("MonthlyCharges", "-1"), ("Contract", "?"),
                                        ("tenure", "1.5")])
def test_invalid(name, value):
    with pytest.raises(ValueError, match=name if name != "customerID" else "plain-text"):
        parse([dict(EXAMPLE, **{name: value})])


def test_new_customer():
    assert parse([dict(EXAMPLE, tenure=0, TotalCharges="")]).TotalCharges.iloc[0] == 0
