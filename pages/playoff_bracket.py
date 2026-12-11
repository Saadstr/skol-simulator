import streamlit as st

from src.reports import decode_bracket
from ui import charts
from ui.common import app_state, footnote, pct

state = app_state()
league, ctx = state.league, state.ctx
inp = ctx.inputs(state.model)
summary = state.summary()

st.title("Projected Bracket")
st.markdown("<div class='skol-lead'>The playoff bracket that came up most often across all simulated seasons."
            "</div>", unsafe_allow_html=True)

key, count = summary.most_common_bracket()
br = decode_bracket(key)
st.plotly_chart(charts.bracket_figure(br, league, inp.p_home_site, inp.p_neutral, ""), width="stretch")
champ = int(br["champion"])
c1, c2 = st.columns(2)
c1.metric("Champion in this bracket", league.names[champ])
c2.metric(f"{league.teams[champ]} chance to win it all", pct(summary.reach[champ, 5]))
st.caption(f"Gold marks the winner of each game; hover a game for the head-to-head odds. Even the most common "
           f"bracket is rare: this exact one happened in {count:,} of {summary.n:,} simulated seasons. "
           "More brackets and individual simulated seasons are under Data > Simulated Seasons.")
footnote(state)
