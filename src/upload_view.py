"""Dataset overview independent of the Telco model."""
import altair as alt
import pandas as pd
import streamlit as st
from src.features import DERIVED_COLUMNS, engineer_features


def feature_preview(rows, metrics):
    with st.expander("Explore 8 engineered features"):
        st.caption("Calculated from the existing Telco inputs for every customer. "
                   "The spending difference is the current bill minus the historical monthly average. "
                   "At zero months we use the current bill as the average.")
        if metrics:
            if metrics.get("Derived features"):
                st.caption("The active model uses these eight features alongside the 17 original inputs.")
            else:
                st.caption("The active model uses the 17 original inputs. These eight features are for analysis.")
        st.caption("Service counts include active phone, extra lines, internet and add-ons. "
                   "Support includes security, backup, device protection and tech support. "
                   "New customer means 0–6 months. The two flags use 1 for yes and 0 for no.")
        features = engineer_features(rows)[DERIVED_COLUMNS]
        features.insert(0, "customerID", rows["customerID"])
        st.dataframe(features, hide_index=True, use_container_width=True, column_config={
            "customerID": "Customer ID",
            "AverageMonthlySpend": st.column_config.NumberColumn("Average monthly spend", format="$%.2f"),
            "MonthlyChargeDifference": st.column_config.NumberColumn("Bill difference", format="$%.2f"),
            "TotalServices": "Services", "SupportServiceCount": "Support services",
            "IsNewCustomer": "New customer", "AutoPayment": "Auto payment",
            "TenureGroup": "Tenure (months)", "ContractInternetInteraction": "Contract / Internet",
        })
        st.download_button("Download engineered features", features.to_csv(index=False, float_format="%.2f"),
                           "customer_features.csv", "text/csv")


def show_table(table):
    st.subheader(f"All uploaded rows · {len(table):,}")
    # Keep large uploads below the browser message limit while retaining access to every row.
    size = 1000
    page = 1
    if len(table) > size:
        pages = (len(table) + size - 1) // size
        page = st.number_input(f"Page (1–{pages})", 1, pages, 1)
    start = (page - 1) * size
    st.dataframe(table.iloc[start:start + size], use_container_width=True, hide_index=True)


def dataset_overview(table, reason):
    blanks = table.apply(lambda col: col.str.strip().eq(""))
    counts = blanks.sum()
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(table):,}")
    b.metric("Columns", f"{len(table.columns):,}")
    c.metric("Empty cells", f"{counts.sum():,}")
    d.container(key="net").metric("Complete rows", f"{(~blanks.any(axis=1)).mean():.1%}")

    left, right = st.columns(2)
    with left.container(border=True, key="riskbox"):
        st.subheader("Value distribution")
        distinct = table.nunique()
        choices = distinct[(distinct > 1) & (distinct < len(table))]
        default = table.columns.get_loc(choices.idxmin()) if len(choices) else 0
        field = st.selectbox("Explore a column", table.columns.tolist(), index=int(default))
        values = table.loc[~blanks[field], field]
        numeric = pd.to_numeric(values, errors="coerce")
        if values.empty:
            st.info("This column is empty. Choose another column.")
        else:
            if numeric.nunique() > 10 and numeric.between(-1e300, 1e300).all():
                freq = pd.cut(numeric.astype(float), bins=10, duplicates="drop").value_counts(sort=False)
                freq.index = [str(interval) for interval in freq.index]
                st.caption("Nonempty values grouped into ranges")
            else:
                freq = values.value_counts().head(10)
                st.caption("Up to 10 most frequent nonempty values")
            bars(freq, "#107f74")
    with right.container(border=True, key="gainbox"):
        st.subheader("Column completeness")
        st.caption("Filled cells per column, starting with the least complete")
        bars((len(table) - counts).nsmallest(10), "#345ac4")
    show_table(table)
    with st.expander("Why are churn predictions unavailable?"):
        st.write("The prediction model requires telecom customer records. "
                 "Download the example under Customer data to see the required format.")
        st.text(reason)


def bars(counts, color):
    data = pd.DataFrame({"Label": counts.index.astype(str), "Rows": counts.to_numpy()})
    chart = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=3).encode(
        y=alt.Y("Label:N", sort=None, title=None),
        x=alt.X("Rows:Q", axis=alt.Axis(tickMinStep=1)),
        tooltip=["Label:N", "Rows:Q"])
    st.altair_chart(chart.properties(height=220), use_container_width=True)


def prediction_table(table, probabilities):
    name = "Predicted churn (%)"
    while name in table.columns:
        name += " (model)"
    result = table.copy()
    result.insert(0, name, (probabilities * 100).round(3))
    return result
