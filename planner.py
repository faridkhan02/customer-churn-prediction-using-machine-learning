from src import config
import pandas as pd
import streamlit as st
from src.dashboard import train

from src.campaign import plan, score, split_data
from src import client
from src.features import RAW_COLUMNS, CATEGORICAL
from src.data import load_data

st.set_page_config(page_title="Retention planner", layout="wide")




st.caption(config.APP_NAME)
st.title("Who should we contact first?")
mode = st.sidebar.radio("Planner scoring", ["Local", "FastAPI"], horizontal=True)
if mode == "FastAPI":
    st.sidebar.caption(f"Customer features go to {config.API_URL}. IDs stay local.")
    st.sidebar.button("Check connection")
    try:
        health = client.request("/health")
        winner = health["model"]
        st.sidebar.success(f"Connected · {winner}")
        metrics = None
        if health["metrics_available"]:
            metrics = client.request("/metrics")["models"][winner]
    except (client.APIError, KeyError, TypeError) as error:
        st.error(f"FastAPI connection failed. {error}")
        st.stop()
else:
    winner, (model, calibration), rows, reports, _, _ = train()
    metrics = reports[winner]
st.caption(f"Selected model · {winner}")
with st.sidebar:
    st.header("Campaign assumptions")
    limit = st.number_input("Maximum contacts", 1, 100000, config.MAX_CONTACTS)
    cost = st.number_input("Cost per contact ($)", 0., 10000., config.CONTACT_COST)
    save = st.slider("Share of would-be churners saved (%)", 0., 100., config.SAVE_RATE * 100, 0.1)
    months = st.slider("Extra months retained", 1, 24, config.RETENTION_MONTHS)
    margin = st.slider("Gross margin (%)", 0., 100., config.GROSS_MARGIN * 100, 0.1)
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
    if mode == "FastAPI":
        rows = split_data()[2].drop(columns="Churn")
    st.download_button("Download example CSV", rows.head(20).to_csv(index=False), "example.csv")

if mode == "FastAPI":
    try:
        p = client.batch_scores(rows, winner)
    except client.APIError as error:
        st.error(str(error))
        st.stop()
else:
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
    if mode == "FastAPI":
        st.subheader("Customer review")
        selected = st.selectbox("Priority customer", queue.customerID.tolist())
        profile = rows.loc[rows.customerID == selected, RAW_COLUMNS].to_dict("records")[0]
        if st.button("Explain risk and find local guidance"):
            try:
                explanation = client.request("/explain", profile)
                st.caption(f"Before calibration · signed contributions in {explanation['units']}")
                st.bar_chart(pd.Series(explanation["contributions"], name="Impact"), horizontal=True)
            except client.APIError as error:
                st.warning(str(error))
            try:
                for section in client.request("/recommend", profile)["guidance"]:
                    st.write(section)
            except client.APIError as error:
                st.warning(str(error))
with st.expander("Model performance on the IBM test set"):
    st.write(metrics or "No saved metrics available.")
    st.caption("Lower Brier scores mean smaller probability errors. The top 100 count uses risk alone, before campaign costs or revenue.")
