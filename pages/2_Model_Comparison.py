from src import config
import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from src.dashboard import train

st.set_page_config(page_title="Model comparison", layout="wide")
st.title("Model comparison")
winner, _, _, reports, scores, y = train()
st.subheader(f"Planner model · {winner}")
st.caption(f"Highest mean average precision (AP) across {config.CV_FOLDS} training folds wins. "
           "Other metrics use the held-out test set. Lower Brier scores indicate smaller probability errors.")
table = pd.DataFrame.from_dict(reports, orient="index").sort_values("CV AP", ascending=False)
st.dataframe(table.round(5), use_container_width=True)

for col, title, x, z, curve in zip(
        st.columns(2), ["ROC", "Precision–recall"], ["False positive rate", "Recall"],
        ["True positive rate", "Precision"], [roc_curve, precision_recall_curve]):
    points = []
    for name, p in scores.items():
        a, b, _ = curve(y, p)
        if curve == precision_recall_curve:
            a, b = b, a
        points.append(pd.DataFrame({x: a, z: b, "Model": name, "Step": range(len(a))}))
    chart = alt.Chart(pd.concat(points, ignore_index=True)).mark_line().encode(
        x=alt.X(x, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(z, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
        order="Step:Q", tooltip=["Model", x, z])
    col.subheader(title)
    col.altair_chart(chart, use_container_width=True)

st.subheader("Confusion matrix")
st.caption("Explore test predictions here. The planner still ranks customers by expected net gain.")
name = st.selectbox("Classifier", table.index.tolist())
threshold = st.slider("Flag customers at or above this risk", 0., 1., config.PREDICTION_THRESHOLD, .01)
matrix = confusion_matrix(y, scores[name] >= threshold, labels=[False, True])
tn, fp, fn, tp = matrix.ravel()
a, b, c = st.columns(3)
a.metric("Flagged", int(tp + fp))
b.metric("Precision", f"{tp/(tp+fp):.1%}" if tp + fp else "N/A")
c.metric("Recall", f"{tp/(tp+fn):.1%}")
st.table(pd.DataFrame(matrix, index=["Actually stayed", "Actually left"],
                      columns=["Predicted stay", "Predicted leave"]))
st.write(f"{fp} false alarms and {fn} missed churners among {len(y):,} customers.")
cost = fn * config.COST_MISSED_CHURNER + fp * config.COST_WASTED_OFFER
st.metric("Estimated error cost", f"{cost:,.2f}")
st.caption(f"Assumes {config.COST_MISSED_CHURNER:g} per missed churner and "
           f"{config.COST_WASTED_OFFER:g} per false alarm. These are illustrative costs.")
