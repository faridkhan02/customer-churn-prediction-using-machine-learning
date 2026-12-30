from src import config
import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from src.campaign import feature_comparison
from src.dashboard import alternative_scores, train

from src.ui import header

header(2)
winner, _, _, reports, scores, y = train()
table = pd.DataFrame.from_dict(reports, orient="index").sort_values("CV AP", ascending=False)
st.caption(f"{winner} leads on average precision across {config.CV_FOLDS} training folds. "
           "The campaign planner ranks customers by estimated net gain, independent of these flags.")

classifier, controls = st.columns([1, 2])
name = classifier.selectbox("Classifier", table.index.tolist())
cutoff = reports[name]["F1 threshold"]
mode = controls.radio("Flag customers at or above this risk",
                      [f"Tuned · {cutoff:.0%}", "Baseline · 50%", "Manual"], horizontal=True)
threshold = cutoff
if mode == "Baseline · 50%":
    threshold = 0.50
elif mode == "Manual":
    threshold = st.slider("Churn risk", 0, 100, round(cutoff * 100), format="%d%%") / 100

st.subheader(f"{name} at {threshold:.0%} risk")
st.caption(f"Results on {len(y):,} test customers. Changes are in percentage points versus 50% risk. "
           "The tuned cutoff maximizes F1 on validation data only.")
matrix = confusion_matrix(y, scores[name] >= threshold, labels=[False, True])
tn, fp, fn, tp = matrix.ravel()
baseline = confusion_matrix(y, scores[name] >= .5, labels=[False, True])


def measures(counts):
    tn, fp, fn, tp = counts.ravel()
    return {
        "Precision": tp / (tp + fp) if tp + fp else None,
        "Recall": tp / (tp + fn),
        "F1-score": 2 * tp / (2 * tp + fp + fn),
        "Accuracy": (tp + tn) / counts.sum(),
    }


reference = measures(baseline)
for col, (label, value) in zip(st.columns(4), measures(matrix).items()):
    delta = None
    if threshold != .5 and value is not None and reference[label] is not None:
        delta = f"{100 * (value - reference[label]):+.2f} pp"
    col.metric(label, f"{value:.2%}" if value is not None else "N/A", delta)

left, right = st.columns([3, 2])
left.subheader("Confusion matrix")
left.table(pd.DataFrame(matrix, index=["Actually stayed", "Actually left"],
                        columns=["Predicted stay", "Predicted leave"]))
right.subheader(f"{tp + fp:,} customers flagged")
right.write(f"Found **{tp:,} of {tp + fn:,}** churners. "
            f"Missed **{fn:,}** and raised **{fp:,}** false alarms.")
if threshold != .5:
    right.caption(f"At 50% risk, the model found {baseline[1, 1]:,} churners "
                  f"and raised {baseline[0, 1]:,} false alarms.")
cost = fn * config.COST_MISSED_CHURNER + fp * config.COST_WASTED_OFFER
right.caption(f"Estimated error cost is {cost:,.0f}, assuming {config.COST_MISSED_CHURNER:g} "
              f"per missed churner and {config.COST_WASTED_OFFER:g} per false alarm.")

st.subheader("Test results at each model’s tuned cutoff")
columns = {"F1 threshold": "Cutoff", "Test precision": "Precision", "Test recall": "Recall",
           "Test F1": "F1-score", "Test accuracy": "Accuracy"}
comparison = table[list(columns)].rename(columns=columns).map(lambda v: f"{v:.2%}")
comparison["ROC AUC"] = table["ROC AUC"].round(3)
comparison["Churners in top 100"] = table["Top 100 churners"]
st.dataframe(comparison, use_container_width=True)
with st.expander("Model selection and calibration"):
    st.caption("Each validation customer was scored by a calibrator fitted on other validation rows. "
               "We checked cutoffs from 0% to 100% in 1% steps and kept the highest cutoff tied for best F1. "
               "Lower Brier scores mean smaller probability errors.")
    st.dataframe(table[["CV AP", "Validation F1", "Test AP", "Uncalibrated Brier",
                        "Calibrated Brier", "Settings"]].round(5), use_container_width=True)

st.subheader("Feature engineering")
active = "25 features including 8 derived fields" if config.ADVANCED_FEATURES else "17 original inputs"
st.caption(f"The active model uses {active}. Compare average precision (AP) on the same "
           "training folds. Higher is better. Running this comparison leaves predictions unchanged.")
if st.toggle("Compare original and advanced features"):
    current = table["CV AP"].to_dict()
    other = alternative_scores(not config.ADVANCED_FEATURES)
    results = (feature_comparison(other, current) if config.ADVANCED_FEATURES
               else feature_comparison(current, other))
    st.dataframe(results, use_container_width=True, column_config={
        col: st.column_config.NumberColumn(format="%.5f") for col in results.columns
    })
    change = results["Advanced AP"].max() - results["Original AP"].max()
    st.caption(f"Change in best AP across models is {change:+.5f}. "
               "The comparison excludes validation and test customers.")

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
