import pandas as pd
from src.analysis import summarize


def test_tenure_boundaries_and_counts():
    sample = pd.DataFrame({"tenure": [0, 6, 7, 12, 13, 24, 25, 48, 49],
                           "Churn": ["Yes", "No"] * 4 + ["Yes"]})
    result = summarize(sample, "Tenure (months)")
    assert result.Customers.tolist() == [2, 2, 2, 2, 1]
    assert result.Left.sum() == 5
    assert result.Rate.tolist() == [.5, .5, .5, .5, 1]


def test_filtered_groups():
    rows = pd.DataFrame({"Contract": ["A", "B", "B"], "Churn": ["No", "Yes", "Yes"]})
    assert summarize(rows.iloc[1:], "Contract").Rate.tolist() == [1.]
