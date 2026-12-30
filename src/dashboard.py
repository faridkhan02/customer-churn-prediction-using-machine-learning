import streamlit as st
from src.campaign import compare, feature_scores

train = st.cache_resource(show_spinner="Comparing three models with cross-validation…")(compare)
alternative_scores = st.cache_data(show_spinner="Training the alternative feature set…")(feature_scores)
