"""Shared presentation for the Streamlit pages."""
import streamlit as st
import altair as alt
import pandas as pd
from src import config

PAGES = [
    ("planner.py", "Campaign planner", "dashboard"),
    ("pages/1_Churn_Explorer.py", "Churn explorer", "query_stats"),
    ("pages/2_Model_Comparison.py", "Model comparison", "leaderboard"),
    ("pages/3_Explainable_AI.py", "Explainable AI", "account_tree"),
    ("pages/4_Retention_Advisor.py", "Retention advisor", "forum"),
    ("pages/5_Model_Monitoring.py", "Model Monitoring", "monitoring"),
]


def header(index):
    title = PAGES[index][1]
    st.set_page_config(page_title=f"{title} · RetainIQ", page_icon=":material/insights:", layout="wide")
    st.html("""<style>
    .stMainBlockContainer{padding:3.8rem 3.3% 3rem;max-width:1550px}
    [data-testid="stSidebar"]{border-right:1px solid #dde5ee}
    [data-testid="stSidebarUserContent"]{padding-top:1.7rem}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.72rem}
    [data-testid="stPageLink"] a{padding:9px 12px;font-weight:500}
    [data-testid="stPageLink"] a[aria-current="page"]{background:#def4ed;color:#006858}
    .brand:before{content:"";width:34px;height:34px;border-radius:10px;background:
      linear-gradient(white,white) 8px 16px/4px 10px no-repeat,
      linear-gradient(white,white) 15px 11px/4px 15px no-repeat,
      linear-gradient(white,white) 22px 7px/4px 19px no-repeat,#007868}
    .st-key-net [data-testid="stMetricValue"] *{color:white!important}
    .st-key-riskbox,.st-key-gainbox{background:white;border-radius:14px;border-color:#dfe6ee!important}
    [data-testid="stSidebarUserContent"]{padding-top:0!important}
    [data-testid="stSidebarHeader"]{height:3.5rem}
    .brand{display:flex;gap:11px;align-items:center;font-size:23px;font-weight:750;letter-spacing:-.8px;margin-bottom:14px}
    .eyebrow{font-size:11px;font-weight:700;color:#007868;text-transform:uppercase;letter-spacing:1.6px}
    [data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"]>div[style*="border: 1px"]{
        background:white;border:1px solid #dfe6ee!important;border-radius:14px}
    [data-testid="stMetric"]{padding:14px 18px}
    [data-testid="stMetricLabel"] p{color:#526479;font-size:14px}
    [data-testid="stMetricValue"]{font-size:clamp(22px,2.2vw,34px);font-weight:650;letter-spacing:-.8px}
    .st-key-net [data-testid="stMetric"]{background:#0a524c;color:white;border-color:#0a524c!important}
    .st-key-net [data-testid="stMetric"] p{color:#d5f4e9}
    h1{letter-spacing:-1px;font-size:2rem!important;padding:0!important}
    h2,h3{font-size:1.15rem!important;letter-spacing:-.3px;padding:.15rem 0!important}
    @media(max-width:760px){.stMainBlockContainer{padding:4rem 1rem}}
    </style>""")
    with st.sidebar:
        st.html("""<div class="brand">RetainIQ</div>""")
        for page, label, icon in PAGES:
            st.page_link(page, label=label, icon=f":material/{icon}:")
        st.divider()
        if config.PUBLIC_DEMO:
            st.caption("Public demo · Use sample or synthetic data only. Keep personal and confidential records off this site.")
    from html import escape
    st.html(f'<div class="eyebrow">{escape(config.APP_NAME)}</div>')
    st.title(title)


def overview(probabilities, queue):
    left, right = st.columns(2)
    with left.container(border=True, key="riskbox"):
        st.subheader("Churn risk distribution")
        st.caption("All customers grouped by predicted risk")
        data = pd.DataFrame({"Risk": probabilities})
        bars = alt.Chart(data).mark_bar(color="#107f74", cornerRadiusTopLeft=3,
                                        cornerRadiusTopRight=3).encode(
            x=alt.X("Risk:Q", bin=alt.Bin(step=.1, extent=[0, 1]), title=None,
                    scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", tickCount=5)),
            y=alt.Y("count():Q", title=None, axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("Risk:Q", bin=alt.Bin(step=.1, extent=[0, 1]), format=".0%"),
                     alt.Tooltip("count():Q", title="Customers")])
        st.altair_chart(bars.properties(height=176), use_container_width=True)
    with right.container(border=True, key="gainbox"):
        st.subheader("Estimated net gain")
        st.caption("Cumulative gain as you contact customers in priority order")
        data = pd.DataFrame({"Contacts": range(len(queue)+1),
                             "Gain": [0, *queue["Estimated net"].cumsum()]})
        curve = alt.Chart(data).mark_area(
            line={"color": "#345ac4", "strokeWidth": 3},
            color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=0, y2=1,
                               stops=[alt.GradientStop(color="#afc7ff", offset=0),
                                      alt.GradientStop(color="#f6f9ff", offset=1)])).encode(
            x=alt.X("Contacts:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Gain:Q", title=None, axis=alt.Axis(format="$,.0f")),
            tooltip=["Contacts", alt.Tooltip("Gain:Q", format="$,.2f")])
        st.altair_chart(curve.properties(height=176), use_container_width=True)
