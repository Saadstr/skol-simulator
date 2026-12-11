import pandas as pd
import streamlit as st

from src.config import VIKINGS
from ui import charts
from ui.common import app_state

state = app_state()
league, ctx = state.league, state.ctx
elo = ctx.fb.elo
season = state.data.current_season
ep = state.models.elo_params

st.title("Elo Ratings")
st.markdown(f"<div class='skol-lead'>Team strength ratings: every franchise starts at 1500 in "
            f"{int(elo.history['season'].min())}, gains points for wins and loses them for losses (more for "
            f"bigger margins and upsets), and drifts {ep.revert:.0%} back toward 1500 each offseason.</div>",
            unsafe_allow_html=True)

hist = elo.history
c1, c2 = st.columns([3, 1])
teams = c1.multiselect("Teams", sorted(league.teams), default=[VIKINGS], max_selections=6)
first = int(hist["season"].min())
start = c2.slider("From season", first, season, max(first, season - 9))
if teams:
    st.plotly_chart(charts.elo_history(hist, teams, dict(zip(league.teams, league.names)), start), width="stretch")

st.subheader("Current ratings")
rows = []
for t in league.teams:
    i = league.index[t]
    _, qb_name, _ = ctx.fb.current_qb(t)
    rows.append({"Team": league.names[i], "Elo": round(elo.current_rating(t, season)), "Starting QB": qb_name or ""})
cur = pd.DataFrame(rows).sort_values("Elo", ascending=False).reset_index(drop=True)
cur.index += 1
st.dataframe(cur, width="stretch", height=35 * len(cur) + 40)
st.caption(f"K = {ep.k:g}, home-field edge = {ep.hfa:g} Elo points. Starting QB is the most recent listed starter "
           "in the data.")
