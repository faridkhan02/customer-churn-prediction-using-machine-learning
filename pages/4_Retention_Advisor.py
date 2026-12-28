from typing import get_args

import streamlit as st
from src import config
from src.advisor import Focus, draft, guidance, ready, signals
from src.dashboard import train

st.set_page_config(page_title="Retention advisor", layout="wide")
st.title("Retention advisor")
if not config.ENABLE_RAG:
    st.info("Set ENABLE_RAG=true in .env and restart Streamlit.")
    st.stop()

winner, _, rows, _, scores, _ = train()
risk = scores[winner]
order = (-risk).argsort()
customer = st.selectbox("Test customer · highest risk first", rows.customerID.iloc[order].tolist())
i = rows.customerID.tolist().index(customer)
tags = signals(rows.iloc[i])
st.metric("Estimated churn risk", f"{risk[i]:.1%}")
st.write("Profile signals · " + " · ".join(tags))
focus = st.selectbox("Conversation focus", get_args(Focus))
try:
    docs, sources, context = guidance(tags, focus)
except (OSError, ValueError):
    st.error("Check the knowledge folder and its Markdown sections.")
    st.stop()
if not docs:
    st.info("No matching guidance. Check the knowledge folder or try another focus.")
    st.stop()

st.subheader("Matching playbook sections")
st.caption("Illustrative guidance for human review. These signals do not establish causes.")
st.text(sources)
st.subheader("Optional Groq draft")
if not ready():
    st.info("Local mode. To enable drafts, configure Groq in .env and restart Streamlit.")
else:
    with st.expander("Review what will be sent to Groq"):
        st.text(context)
    if st.button("Send reviewed context to Groq and draft", type="primary"):
        with st.spinner("Preparing draft…"):
            answer = draft(context)
        if answer:
            st.caption("AI draft · Verify each suggestion against the sources before use.")
            st.text(answer)
        else:
            st.warning("No draft available. Use the local guidance above.")
