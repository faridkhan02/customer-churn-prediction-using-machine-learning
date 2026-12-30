import altair as alt
import streamlit as st
from src import config
from src.dashboard import train, training_key
from src.features import engineer_features

from src.ui import header

header(3)
if not config.ENABLE_SHAP:
    st.info("Set ENABLE_SHAP=true and restart Streamlit to enable explanations.")
    st.stop()

from src.explain import explain


@st.cache_data(max_entries=1, show_spinner="Computing SHAP contributions…")
def contributions(key):
    _, (pipe, _), sample, *_ = train()
    return explain(pipe, sample)


winner, (model, _), rows, _, scores, _ = train()
effects, base, units = contributions(training_key())
st.caption(f"{winner} · SHAP explains the classifier before probability calibration. "
           f"Effects are in {units}. Associations do not establish causes.")
limit = st.slider("Features to display", 1, len(effects.columns),
                  min(config.SHAP_TOP_FEATURES, len(effects.columns)))
customer = st.selectbox("Test customer", rows.customerID.tolist())
i = rows.customerID.tolist().index(customer)
local = effects.iloc[i]
a, b, c = st.columns(3)
a.metric("Planner risk after calibration", f"{scores[winner][i]:.1%}")
b.metric(f"Baseline ({units})", f"{base:.3f}")
c.metric(f"Model score ({units})", f"{base + local.sum():.3f}")
st.subheader("Individual prediction")
st.caption("Orange raises the model score. Teal lowers it. Hover to see the customer’s value.")
data = local.loc[local.abs().nlargest(limit).index].rename("Impact").rename_axis("Feature").reset_index()
profile = engineer_features(rows.iloc[[i]]).iloc[0] if config.ADVANCED_FEATURES else rows.iloc[i]
data["Value"] = [str(profile[field]) for field in data.Feature]
chart = alt.Chart(data).mark_bar().encode(
    x=alt.X("Impact:Q", title=f"Contribution in {units}"),
    y=alt.Y("Feature:N", sort=None, title=None),
    color=alt.condition("datum.Impact > 0", alt.value("#D46521"), alt.value("#008579")),
    tooltip=["Feature", "Value", "Impact"])
st.altair_chart(chart, use_container_width=True)
st.subheader(f"Across {len(rows):,} test customers")
global_scores = effects.abs().mean().nlargest(limit).rename("Mean absolute impact")
st.bar_chart(global_scores, horizontal=True, color="#008579")
