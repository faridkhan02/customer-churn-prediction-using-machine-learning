import streamlit as st
from src.campaign import compare

train = st.cache_resource(show_spinner="Comparing three models with cross-validation…")(compare)
