from src import config
import pandas as pd
import streamlit as st
from src.dashboard import train

from src.campaign import plan, score, split_data
from src import client
from src.features import RAW_COLUMNS
from src.uploads import COLUMNS, read_table, customer_rows, matching_columns
from src.upload_view import dataset_overview, feature_preview, prediction_table, show_table
from src.data import load_data

from src.ui import header, overview

header(0)
source, actions = st.columns([3, 1], vertical_alignment="center")
with actions.popover("Customer data", icon=":material/upload_file:", use_container_width=True):
    st.caption("Explore any CSV. Telecom records with the example fields also get churn predictions.")
    upload = st.file_uploader("Upload a CSV", type="csv")
    template = split_data()[2].drop(columns="Churn")
    example = template[COLUMNS].head(20).to_csv(index=False)
    st.download_button("Download example CSV", example, "example.csv")
dataset = upload.name if upload else "IBM Telco test sample"
st.session_state.pop("monitor_batch", None)
if upload:
    try:
        table = read_table(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        st.stop()
    try:
        inputs = matching_columns(table, RAW_COLUMNS)
        if not inputs.empty:
            st.session_state["monitor_batch"] = (upload.name, inputs)
        uploaded_rows = customer_rows(table, load_data())
    except ValueError as error:
        source.text(f"{dataset}   •   Dataset overview")
        dataset_overview(table, str(error))
        st.stop()

mode = "Local"
if not config.PUBLIC_DEMO:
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
        if upload:
            show_table(table)
        st.stop()
else:
    winner, (model, calibration), rows, reports, _, _ = train()
    metrics = reports[winner]

with st.sidebar:
    st.header("Campaign assumptions")
    limit = st.number_input("Maximum contacts", 1, 100000, config.MAX_CONTACTS)
    cost = st.number_input("Cost per contact ($)", 0., 10000., config.CONTACT_COST)
    save = st.slider("Assumed save rate (%)", 0., 100., config.SAVE_RATE * 100, 0.1)
    months = st.slider("Extra months retained", 1, 24, config.RETENTION_MONTHS)
    margin = st.slider("Gross margin (%)", 0., 100., config.GROSS_MARGIN * 100, 0.1)
    st.caption("These are illustrative assumptions. Measure the effect of outreach with a randomized control group.")

rows = uploaded_rows if upload else template
source.caption(f"{dataset}   •   {winner}   •   {mode} scoring")
if mode == "FastAPI":
    try:
        p = client.batch_scores(rows, winner)
    except client.APIError as error:
        st.error(str(error))
        if upload:
            show_table(table)
        st.stop()
else:
    p = score(model, calibration, rows)
queue = plan(rows, p, limit, save / 100, months, margin / 100, cost)
a, b, c, d = st.columns(4)
a.metric("Customers scored", f"{len(rows):,}")
b.metric("Contacts", len(queue))
c.metric("Campaign cost", f"${len(queue)*cost:,.0f}")
d.container(key="net").metric("Estimated net gain", f"${queue['Estimated net'].sum():,.0f}")
overview(p, queue)
if upload:
    results = prediction_table(table, p)
    show_table(results)
    # Export only validated IDs and generated scores, never spreadsheet formulas from extra fields.
    scores = rows[["customerID"]].copy()
    scores["Predicted churn (%)"] = results.iloc[:, 0]
    st.download_button("Download all predictions", scores.to_csv(index=False), "predictions.csv")
    st.caption("The contact limit applies only to the priority list below.")
heading, export = st.columns([3, 1], vertical_alignment="center")
heading.subheader("Priority list")
st.caption("Only positive estimates qualify. Net gain equals calibrated risk × save rate × monthly charge × extra months × margin, less contact cost.")
if queue.empty:
    st.info("No contacts break even under these assumptions.")
else:
    display = queue.copy()
    display["Churn risk"] *= 100
    st.dataframe(display, hide_index=True, use_container_width=True, column_config={
        "customerID": "Customer ID",
        "MonthlyCharges": st.column_config.NumberColumn("Monthly bill", format="$%.2f"),
        "Churn risk": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Estimated net": st.column_config.NumberColumn(format="$%.2f")})
    export.download_button("Export priority list", queue.to_csv(index=False, float_format="%.5f"), "priority.csv", type="primary", use_container_width=True)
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
feature_preview(rows, metrics)
with st.expander("Model performance on the IBM test set"):
    st.write(metrics or "No saved metrics available.")
    st.caption("Lower Brier scores mean smaller probability errors. The top 100 count uses risk alone, before campaign costs or revenue.")
