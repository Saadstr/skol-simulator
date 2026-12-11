"""SKOL Simulator - Streamlit entry point.

Run locally with:  streamlit run app.py
"""
import streamlit as st

from src.config import APP_NAME

st.set_page_config(page_title=APP_NAME, page_icon="🏈", layout="wide", initial_sidebar_state="collapsed")

from ui.common import inject_css  # noqa: E402

inject_css()

pages = {
    "": [
        st.Page("pages/overview.py", title="Overview", default=True),
        st.Page("pages/teams.py", title="Teams"),
        st.Page("pages/scenario_builder.py", title="What If", url_path="what-if"),
        st.Page("pages/playoff_bracket.py", title="Bracket", url_path="bracket"),
        st.Page("pages/cope_mode.py", title="Cope Mode", url_path="cope"),
    ],
    "Data": [
        st.Page("pages/data_projections.py", title="Projections", url_path="data-projections"),
        st.Page("pages/data_standings.py", title="Standings", url_path="data-standings"),
        st.Page("pages/data_simulations.py", title="Simulated Seasons", url_path="data-simulations"),
        st.Page("pages/data_elo.py", title="Elo Ratings", url_path="data-elo"),
        st.Page("pages/model_performance.py", title="Model Performance", url_path="data-models"),
        st.Page("pages/settings.py", title="Settings", url_path="data-settings"),
    ],
}
st.navigation(pages, position="top").run()
