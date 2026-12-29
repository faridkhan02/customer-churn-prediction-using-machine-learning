"""On-demand input drift checks for RetainIQ."""
import altair as alt
import streamlit as st

from src.campaign import split_data
from src.features import RAW_COLUMNS
from src.monitoring import HIGH, MIN_ROWS, MODERATE, compare_inputs
from src.ui import header
from src.uploads import matching_columns, read_table


def select_batch(test):
    planner = st.session_state.get("monitor_batch")
    sources = ["Test sample", "Shift example", "Upload CSV"]
    if planner is not None:
        sources.insert(0, "Planner upload")
    source = st.radio("Compare training data with", sources, horizontal=True)
    if source == "Planner upload":
        filename, batch = planner
        st.text(f"Campaign planner file · {filename}")
        return batch
    if source == "Test sample":
        st.caption("Demo · The held-out test customers come from the same dataset as training.")
        return test
    if source == "Shift example":
        st.caption("Demo · Only month-to-month test customers are included, deliberately changing the contract mix.")
        return test[test.Contract.eq("Month-to-month")]

    upload = st.file_uploader("Upload a Telco CSV", type="csv",
                              help="One row per customer. Customer IDs and churn labels are optional and ignored.")
    if upload is None:
        st.info("Include one or more model inputs. Use a representative batch of recent customers.")
        st.download_button("Download example inputs", test[RAW_COLUMNS].to_csv(index=False), "test_inputs.csv")
        st.stop()
    return matching_columns(read_table(upload.getvalue()), RAW_COLUMNS)


def alert(report, small):
    if small:
        st.info(f"Small sample · PSI is exploratory. Use at least {MIN_ROWS} rows in both groups "
                "before interpreting drift alerts.")
    elif (report.Status == "High").any():
        st.warning("High drift · Check data collection and customer mix. If the shift persists, "
                   "evaluate recent labeled customers before deciding whether to retrain.")
    elif (report.Status == "Moderate").any():
        st.warning("Moderate drift · Review the largest changes and compare again on the next batch.")
    elif report.PSI.notna().any():
        st.success("No drift alerts for the measured inputs. Continue checking new batches.")

    absent = report.Status.eq("Absent").sum()
    missing = report.Status.eq("All missing").sum()
    unexpected = report["New or invalid %"].gt(0).sum()
    if absent or missing or unexpected:
        st.warning(f"Check data quality · {absent} absent fields, {missing} entirely blank, "
                   f"{unexpected} with new categories or invalid numbers. Review the table below.")


def plot_ranking(report):
    st.subheader("Largest changes")
    st.caption("Up to eight features ranked by Population Stability Index (PSI)")
    top = report.dropna(subset=["PSI"]).head(8)
    if top.empty:
        st.info("No PSI available for entirely blank columns.")
        return
    bars = alt.Chart(top).mark_bar(cornerRadiusEnd=4, size=17).encode(
        y=alt.Y("Feature:N", title=None, sort=None, axis=alt.Axis(labelLimit=155)),
        x=alt.X("PSI:Q", title=None, axis=alt.Axis(format=".3f")),
        color=alt.Color("Status:N", legend=None, scale=alt.Scale(
            domain=["Stable", "Moderate", "High", "Small sample"],
            range=["#107f74", "#cc7900", "#c54b43", "#657a99"])),
        tooltip=["Feature:N", alt.Tooltip("PSI:Q", format=".4f"), "Status:N"])
    st.altair_chart(bars.properties(height=240), use_container_width=True)


def plot_distribution(report, charts):
    options = [name for name in report.Feature if name in charts]
    field = st.selectbox("Compare distributions", options)
    detail = charts[field]
    change = detail.Current - detail.Training
    largest = detail.loc[change.abs().idxmax()]
    if change.abs().max() < .0005:
        st.caption("The two distributions match to within 0.05 percentage points.")
    else:
        st.caption(f"Largest change · {largest.Range} went from {largest.Training:.1%} "
                   f"to {largest.Current:.1%} of rows.")
    shares = detail.melt(id_vars="Range", value_vars=["Training", "Current"],
                         var_name="Batch", value_name="Share")
    colors = alt.Scale(domain=["Training", "Current"], range=["#345ac4", "#107f74"])
    bars = alt.Chart(shares).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("Share:Q", title=None, axis=alt.Axis(format=".0%")),
        y=alt.Y("Range:N", title=None, sort=None, axis=alt.Axis(labelLimit=180)),
        yOffset=alt.YOffset("Batch:N", sort=["Training", "Current"]),
        color=alt.Color("Batch:N", title=None, scale=colors, legend=alt.Legend(orient="top")),
        tooltip=["Range:N", "Batch:N", alt.Tooltip("Share:Q", format=".2%")])
    st.altair_chart(bars.properties(height=188), use_container_width=True)


header(5)
st.caption("Compare the customer data used for training with a new batch. "
           "Measuring prediction accuracy requires actual churn outcomes.")
training, _, test, _ = split_data()
try:
    current = select_batch(test)
    report, charts = compare_inputs(training, current)
except ValueError as error:
    st.error(str(error))
    st.stop()

small = min(len(training), len(current)) < MIN_ROWS
a, b, c, d = st.columns(4)
a.metric("Training rows", f"{len(training):,}")
b.metric("Current rows", f"{len(current):,}")
c.metric("Features with PSI", f"{report.PSI.count()} / {len(RAW_COLUMNS)}")
flagged = report.Status.isin(["Moderate", "High"]).sum()
d.container(key="net").metric("Drift alerts", "—" if small or not report.PSI.count() else int(flagged))
alert(report, small)

left, right = st.columns(2)
with left.container(border=True, key="riskbox"):
    plot_ranking(report)
with right.container(border=True, key="gainbox"):
    plot_distribution(report, charts)

title, download = st.columns([3, 1], vertical_alignment="center")
title.subheader("Feature report")
export = report.assign(**{"Training rows": len(training), "Current rows": len(current)})
download.download_button("Download report", export.to_csv(index=False, float_format="%.6f"),
                         "input_drift.csv", "text/csv", type="primary", use_container_width=True)
st.caption(f"PSI guide · Stable below {MODERATE:.2f} · Moderate from {MODERATE:.2f} · High from {HIGH:.2f}. "
           "These are guidelines. Check missing values and unexpected inputs before acting.")
st.dataframe(report, hide_index=True, use_container_width=True, column_config={
    "PSI": st.column_config.NumberColumn(format="%.4f"),
    **{col: st.column_config.NumberColumn(format="%.2f%%") for col in report if col.endswith("%")}})
with st.expander("How the comparison works"):
    st.write("The reference is the training split under your current data and split settings. "
             "Numeric ranges use training deciles. Categories come from the training rows. "
             "Blank cells, invalid numbers and unseen categories get separate groups. "
             "Absent or entirely blank columns have no PSI. Customer IDs and churn labels are excluded.")
    st.write("Each bar shows a share of rows. A larger PSI means the shares changed more. "
             "Selection filters or billing changes can shift the mix even when the model still works well.")
