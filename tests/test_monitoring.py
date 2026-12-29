import io
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.features import RAW_COLUMNS
from src.monitoring import compare_inputs, drift_level
from src.uploads import matching_columns, read_table


def test_identical_proportions_with_different_sizes_and_formats():
    reference = pd.DataFrame({"tenure": range(100), "Contract": ["One year", "Two year"] * 50})
    current = pd.concat([reference, reference]).astype(str)
    current["Contract"] = " " + current.Contract.str.upper()
    report, charts = compare_inputs(reference, current)
    assert report.PSI.dropna().tolist() == [0, 0]
    assert (report.Status == "Absent").sum() == len(RAW_COLUMNS) - 2
    assert len(charts["tenure"]) == 10


def test_psi_known_two_group_example():
    reference = pd.DataFrame({"Partner": ["Yes", "No"] * 50})
    current = pd.DataFrame({"Partner": ["Yes"] * 80 + ["No"] * 20})
    report, _ = compare_inputs(reference, current)
    assert report.iloc[0].PSI == pytest.approx(.3 * np.log(4))
    assert report.iloc[0].Status == "High"
    assert [drift_level(x) for x in (.0999, .10, .2499, .25)] == [
        "Stable", "Moderate", "Moderate", "High"]


def test_training_bins_stay_fixed_when_batch_moves_beyond_range():
    reference = pd.DataFrame({"MonthlyCharges": np.arange(200)})
    _, base = compare_inputs(reference, reference)
    report, charts = compare_inputs(reference, reference + 500)
    chart = charts["MonthlyCharges"]
    pd.testing.assert_frame_equal(chart[["Range", "Training"]], base["MonthlyCharges"][["Range", "Training"]])
    assert chart.iloc[-1].Current == 1
    assert report.iloc[0].Status == "High"
    assert np.isfinite(report.iloc[0].PSI)


def test_quality_bins_and_constant_reference():
    training = pd.DataFrame({"tenure": [5] * 100, "Contract": ["Two year"] * 100})
    batch = pd.DataFrame({"tenure": ["1.5", "-1", "inf", "abc", "", 5, 2, 100] * 20,
                          "Contract": ["Two year", None, "Other", " "] * 40})
    report, charts = compare_inputs(training, batch)
    report = report.set_index("Feature")
    assert report.at["tenure", "New or invalid %"] == 50
    assert report.at["tenure", "Current missing %"] == 12.5
    assert report.at["Contract", "Current missing %"] == 50
    assert report.at["Contract", "New or invalid %"] == 25
    assert charts["tenure"].Range.tolist() == ["< 5", "= 5", "> 5", "Invalid", "Missing"]
    assert "Other" not in charts["Contract"].Range.tolist()
    for chart in charts.values():
        assert chart.Current.sum() == pytest.approx(1)
        assert chart.Training.sum() == pytest.approx(1)


def test_partial_csv_without_ids_blank_column_and_small_batch():
    training = pd.DataFrame({"MonthlyCharges": range(100), "Contract": ["Two year"] * 100})
    table = read_table(b"Monthly charge;Contract;Churn;Notes\n123;;Yes;private\n")
    batch = matching_columns(table, RAW_COLUMNS)
    report, charts = compare_inputs(training, batch)
    assert set(charts) == {"MonthlyCharges", "Contract"}
    statuses = report.set_index("Feature").Status
    assert statuses.MonthlyCharges == "Small sample"
    assert statuses.Contract == "All missing"
    assert report.PSI.count() == 1
    assert "private" not in report.to_csv()


def test_unrelated_and_ambiguous_uploads():
    with pytest.raises(ValueError, match="No model inputs"):
        compare_inputs(pd.DataFrame({"tenure": [5]}), pd.DataFrame({"customerID": ["A"], "Churn": ["Yes"]}))
    with pytest.raises(ValueError, match="Two columns"):
        matching_columns(read_table(b"Tenure,Tenure Months\n1,2"), RAW_COLUMNS)


def test_monitor_page_demo_and_csv():
    app = AppTest.from_file("planner.py", default_timeout=20).switch_page("pages/5_Model_Monitoring.py").run()
    assert not app.exception
    assert app.metric[2].value == "17 / 17"
    assert app.metric[3].value == "0"
    app.radio[0].set_value("Shift example").run()
    assert not app.exception
    assert int(app.metric[3].value) > 0
    assert app.dataframe[0].value.iloc[0].Feature == "Contract"
    with patch("streamlit.file_uploader", return_value=io.BytesIO(b"tenure,Cost\n2,45\n")):
        app.radio[0].set_value("Upload CSV").run()
        assert not app.exception
        assert app.metric[1].value == "1"
        assert app.metric[3].value == "—"
        assert app.dataframe[0].value.iloc[0].Status == "Small sample"


def test_planner_handoff_excludes_identifiers_and_target():
    upload = io.BytesIO(b"customerID,Contract,Churn\nprivate,Two year,Yes\n")
    upload.name = "batch.csv"
    with patch("streamlit.file_uploader", return_value=upload):
        app = AppTest.from_file("planner.py", default_timeout=20).run()
    assert not app.exception
    assert app.session_state["monitor_batch"][1].columns.tolist() == ["Contract"]
    app.switch_page("pages/5_Model_Monitoring.py").run()
    assert not app.exception
    assert app.radio[0].value == "Planner upload"
    assert app.metric[1].value == "1"
