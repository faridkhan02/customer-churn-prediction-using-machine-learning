from contextlib import contextmanager
import io
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.api_schema import EXAMPLE
from src.uploads import read_table


@contextmanager
def dashboard(frame):
    upload = io.BytesIO(frame.to_csv(index=False).encode())
    upload.name = "records.csv"
    reference = pd.DataFrame([dict(EXAMPLE, Churn="No")])
    trained = ("demo", (None, None), reference, {"demo": {}}, None, None)
    with patch("streamlit.file_uploader", return_value=upload), \
         patch("src.campaign.split_data", return_value=(None, None, reference)), \
         patch("src.data.load_data", return_value=reference), \
         patch("src.dashboard.train", return_value=trained) as train, \
         patch("src.campaign.score", return_value=np.full(len(frame), 0.8)):
        app = AppTest.from_file("planner.py").run(timeout=15)
        assert not app.exception
        yield app, train


def test_dataset_dashboard_reaches_last_row():
    frame = pd.DataFrame({"Unit": range(1003), "City": ["Delhi", "Pune", ""] + ["Delhi"] * 1000})
    with dashboard(frame) as (app, train):
        train.assert_not_called()
        assert [metric.value for metric in app.metric][:3] == ["1,003", "2", "1"]
        assert len(app.dataframe[0].value) == 1000
        app.selectbox[0].select("Unit").run()
        app.number_input[0].set_value(2).run()
        assert not app.exception
        assert app.dataframe[0].value.Unit.tolist() == ["1000", "1001", "1002"]


def test_predictions_keep_original_fields_and_all_customers():
    frame = pd.DataFrame([dict(EXAMPLE, customerID=f"{i:04}", Zone="North") for i in range(15)])
    with dashboard(frame) as (app, _):
        app.number_input[0].set_value(2).run()
        assert not app.exception
        table = app.dataframe[0].value
        assert table.customerID.tolist() == frame.customerID.tolist()
        assert table.Zone.eq("North").all()
        assert table["Predicted churn (%)"].eq(80).all()
        assert len(app.dataframe[1].value) == 2


def test_keep_duplicate_headers_and_original_values():
    table = read_table(b"Item;Item;Code\nA;B;0002\n")
    assert table.iloc[0].tolist() == ["A", "B", "0002"]
    assert table.columns.is_unique
