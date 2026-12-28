import altair as alt
import streamlit as st

from src.analysis import GROUPS, summarize
from src.data import load_data

st.set_page_config(page_title="Churn Explorer", layout="wide")
st.caption("IBM TELCO   /   HISTORICAL DATA")
st.title("Which customers left?")
st.write("Explore observed churn in the IBM sample. Campaign uploads and predictions stay separate.")
data = load_data()
a, b = st.columns(2)
dimension = a.selectbox("Compare by", list(GROUPS))
low, high = b.slider("Monthly charge ($)", 0, 120, (0, 120))
rows = data[data.MonthlyCharges.between(low, high)]
if rows.empty:
    st.info("No customers in this range. Widen the monthly charge filter.")
    st.stop()

left = rows.Churn.eq("Yes")
a, b, c = st.columns(3)
a.metric("Customers", f"{len(rows):,}")
b.metric("Customers who left", f"{left.sum():,}")
c.metric("Churn rate", f"{left.mean():.1%}")

summary = summarize(rows, dimension)
st.subheader(f"Churn by {dimension.lower()}")
st.caption("The dashed line shows the average for the selected customers. Hover for counts.")
bars = alt.Chart(summary).mark_bar(color="#007E79", cornerRadiusEnd=4, size=26).encode(
    y=alt.Y("Group:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
    x=alt.X("Rate:Q", axis=alt.Axis(format=".0%"), title="Share who left",
            scale=alt.Scale(domain=[0, 1])),
    tooltip=["Group:N", "Customers:Q", "Left:Q", alt.Tooltip("Rate:Q", format=".1%")])
line = alt.Chart(summary.head(1)).mark_rule(color="#E67835", strokeDash=[5, 4]).encode(
    x=alt.datum(float(left.mean())))
st.altair_chart((bars + line).properties(height=55 * len(summary)), use_container_width=True)
st.dataframe(summary.assign(Rate=summary.Rate.map("{:.1%}".format)),
             hide_index=True, use_container_width=True)
st.caption("Small groups can have unstable rates. These differences do not establish cause and effect.")
st.download_button("Download group rates", summary.to_csv(index=False), "churn_rates.csv")
