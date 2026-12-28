import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from src.campaign import fit, plan, score
from src.features import RAW_COLUMNS, CATEGORICAL
from src.data import load_data

st.set_page_config(page_title="Retention planner", layout="wide")


@st.cache_resource(show_spinner="Training and calibrating on IBM Telco data…")
def train():
    with threadpool_limits(limits=1):
        return fit()


st.caption("Customer Churn Prediction Using Machine Learning")
st.title("Who should we contact first?")
model, calibration, rows, metrics = train()
with st.sidebar:
    st.header("Campaign assumptions")
    limit = st.number_input("Maximum contacts", 1, 100000, 100)
    cost = st.number_input("Cost per contact ($)", 0., 10000., 10.)
    save = st.slider("Share of would-be churners saved (%)", 0, 100, 20)
    months = st.slider("Extra months retained", 1, 24, 6)
    margin = st.slider("Gross margin (%)", 0, 100, 60)
    st.caption("These are illustrative assumptions. Measure the effect of outreach with a randomized control group.")

upload = st.file_uploader("Use your own Telco CSV or explore the held-out sample", type="csv")
if upload:
    try:
        rows = pd.read_csv(upload, dtype={"customerID": str})[["customerID", *RAW_COLUMNS]]
        rows["TotalCharges"] = rows.TotalCharges.replace(r"^\s*$", 0, regex=True).fillna(0)
        for col in ["TotalCharges", "tenure", "MonthlyCharges"]:
            if not pd.to_numeric(rows[col]).between(0, float("inf"), inclusive="left").all():
                raise ValueError(f"Invalid {col}")
            rows[col] = pd.to_numeric(rows[col])
        reference = load_data()
        for col in CATEGORICAL:
            if not rows[col].isin(reference[col]).all():
                raise ValueError(f"Unknown value in {col}")
        if rows.empty or rows.customerID.duplicated().any() or rows.isna().any().any() or rows.customerID.str.contains(r"^\s*[=+@-]|^\s*$").any():
            raise ValueError("Provide complete rows with unique, plain-text customer IDs.")
    except (KeyError, ValueError) as error:
        st.error(str(error))
        st.stop()
else:
    st.download_button("Download example CSV", rows.head(20).to_csv(index=False), "example.csv")

p = score(model, calibration, rows)
queue = plan(rows, p, limit, save / 100, months, margin / 100, cost)
a, b, c, d = st.columns(4)
a.metric("Customers scored", f"{len(rows):,}")
b.metric("Contacts", len(queue))
c.metric("Campaign cost", f"${len(queue)*cost:,.0f}")
d.metric("Estimated net gain", f"${queue['Estimated net'].sum():,.0f}")
st.subheader("Priority list")
st.caption("Only positive estimates qualify. Net gain equals calibrated risk × save rate × monthly charge × extra months × margin, less contact cost.")
if queue.empty:
    st.info("No contacts break even under these assumptions.")
else:
    display = queue.copy()
    display["Churn risk"] *= 100
    st.dataframe(display, hide_index=True, use_container_width=True, column_config={
        "Churn risk": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Estimated net": st.column_config.NumberColumn(format="$%.2f")})
    st.download_button("Export priority list", queue.to_csv(index=False, float_format="%.5f"), "priority.csv", type="primary")
with st.expander("Model performance on the IBM test set"):
    st.write(metrics)
    st.caption("Lower Brier scores mean smaller probability errors. The top 100 count uses risk alone, before campaign costs or revenue.")
