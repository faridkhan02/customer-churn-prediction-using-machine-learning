import numpy as np
import pandas as pd
import pytest

from src import campaign
from src.api_schema import EXAMPLE
from src.data import load_data
from src.features import (DERIVED_COLUMNS, RAW_COLUMNS, SUPPORT, build_preprocessor,
                          engineer_features)
from src.uploads import COLUMNS, read_customers


def test_derived_features_use_only_raw_inputs_and_preserve_index():
    row = dict(EXAMPLE, TotalCharges=240, PaymentMethod="Bank transfer (automatic)",
               Churn="Yes", TotalServices=99)
    rows = pd.DataFrame([row], index=[12])
    data = engineer_features(rows)
    assert data.columns.tolist() == RAW_COLUMNS + DERIVED_COLUMNS
    assert data.loc[12, DERIVED_COLUMNS].to_dict() == {
        "AverageMonthlySpend": 80, "MonthlyChargeDifference": 5,
        "TotalServices": 4, "SupportServiceCount": 1, "IsNewCustomer": 1,
        "AutoPayment": 1, "TenureGroup": "0–6",
        "ContractInternetInteraction": "Month-to-month / Fiber optic",
    }
    assert rows.at[12, "TotalServices"] == 99
    pd.testing.assert_frame_equal(data, engineer_features(rows[RAW_COLUMNS]))


def test_zero_months_and_missing_services():
    absent = {name: "No internet service" for name in [*SUPPORT, "StreamingTV", "StreamingMovies"]}
    row = dict(EXAMPLE, **absent, tenure=0, TotalCharges=0, InternetService="No",
               MultipleLines="No phone service", PhoneService="No")
    features = engineer_features(pd.DataFrame([row])).iloc[0]
    assert features.AverageMonthlySpend == EXAMPLE["MonthlyCharges"]
    assert features.MonthlyChargeDifference == 0
    assert features.TotalServices == features.SupportServiceCount == features.AutoPayment == 0


def test_tenure_boundaries_and_service_counts_are_independent_of_batch():
    full = {name: "Yes" for name in [*SUPPORT, "StreamingMovies", "MultipleLines"]}
    rows = pd.DataFrame([dict(EXAMPLE, **full, tenure=t, PaymentMethod="Credit card (automatic)")
                         for t in [6, 7, 13, 25, 49]])
    data = engineer_features(rows)
    assert data.TenureGroup.tolist() == ["0–6", "7–12", "13–24", "25–48", "49+"]
    assert data.IsNewCustomer.tolist() == [1, 0, 0, 0, 0]
    assert data.TotalServices.eq(9).all() and data.SupportServiceCount.eq(4).all()
    assert data.AutoPayment.eq(1).all()
    pd.testing.assert_frame_equal(data.iloc[[2]], engineer_features(rows.iloc[[2]]))


def test_csv_advanced_transform_ignores_supplied_derived_fields_and_handles_unseen_values():
    data = load_data()
    raw = data.iloc[:15][COLUMNS].copy()
    uploaded = read_customers(raw.assign(AutoPayment=999).to_csv(index=False).encode(), data)
    assert list(uploaded) == COLUMNS
    prep = build_preprocessor(advanced=True).fit(raw[RAW_COLUMNS])
    assert list(prep.feature_names_in_) == RAW_COLUMNS
    np.testing.assert_allclose(prep.transform(raw[RAW_COLUMNS]), prep.transform(uploaded[RAW_COLUMNS]))
    assert np.isfinite(prep.transform(raw[RAW_COLUMNS].assign(Contract="New term"))).all()


def test_feature_benchmark_uses_training_rows_only(monkeypatch):
    train, _, _, target = campaign.split_data()

    def check_inputs(rows, labels, advanced):
        assert rows.index.equals(train.index)
        assert labels.equals(target.loc[train.index])
        assert advanced
        return {}

    monkeypatch.setattr(campaign, "_search", check_inputs)
    assert campaign.feature_scores(True) == {}
    result = campaign.feature_comparison({"test": .6}, {"test": .58})
    assert result.loc["test", "AP change"] == pytest.approx(-.02)
