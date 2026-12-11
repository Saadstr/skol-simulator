import datetime as dt

import streamlit as st

from src.models import MODEL_NAMES
from ui.common import app_state, get_data, settings_panel

state = app_state()

st.title("Settings")
st.markdown("<div class='skol-lead'>These apply to every page. The defaults are the best-performing model and "
            "10,000 simulated seasons.</div>", unsafe_allow_html=True)
settings_panel(state)
st.caption(f"Currently using {MODEL_NAMES[st.session_state.cfg_model]} with "
           f"{st.session_state.cfg_sims:,} simulated seasons (seed {st.session_state.cfg_seed}). Model accuracy "
           "is compared under Data > Model Performance.")

st.subheader("Data")
updated = dt.datetime.fromisoformat(state.data.last_updated)
st.markdown(f"Season **{state.data.current_season}** · NFL data from nflverse, updated "
            f"**{updated:%b %d, %Y %H:%M} UTC** · models trained through **{state.models.trained_through}**.")
if st.button("Refresh NFL data"):
    st.session_state.refresh_token += 1
    get_data.clear()
    st.rerun()
