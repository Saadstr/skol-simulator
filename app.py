"""SKOL Simulator - Streamlit entry point.

Run locally with:  streamlit run app.py
"""
import streamlit as st

from src.config import APP_NAME

st.set_page_config(page_title=APP_NAME, page_icon="🏈", layout="wide", initial_sidebar_state="expanded")

from ui.common import inject_css  # noqa: E402

inject_css()

pages = [
    st.Page("pages/league_overview.py", title="League Overview", icon=":material/leaderboard:", default=True),
    st.Page("pages/team_analysis.py", title="Team Analysis", icon=":material/insights:"),
    st.Page("pages/scenario_builder.py", title="What-If Scenarios", icon=":material/tune:"),
    st.Page("pages/playoff_bracket.py", title="Playoff Bracket", icon=":material/account_tree:"),
    st.Page("pages/model_performance.py", title="Model Performance", icon=":material/query_stats:"),
    st.Page("pages/copium_mode.py", title="Copium Mode", icon=":material/sentiment_stressed:"),
]
st.navigation(pages).run()
