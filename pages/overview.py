import pandas as pd
import streamlit as st

from src.config import VIKINGS
from ui import charts
from ui.common import app_state, eliminated_badge, footnote, prob_table

state = app_state()
st.title(f"{state.data.current_season} NFL Playoff Odds")
week = state.current_week
st.markdown(
    "<div class='skol-lead'>" + (f"Week {week} · {state.games_remaining} games left" if week else
                                  "Regular season complete")
    + "</div>",
    unsafe_allow_html=True,
)

table = state.table()
conf = st.segmented_control("Conference", ["AFC", "NFC"], default="AFC", label_visibility="collapsed")
view = table[table["conf"] == (conf or "AFC")].sort_values(["playoffs", "champion"], ascending=False)

prob_table(
    pd.DataFrame({
        "Team": view["name"],
        "Record": view["record"],
        "Projected": [f"{w:.0f}-{l:.0f}" for w, l in zip(view["exp_wins"], view["exp_losses"])],
        "Make playoffs": view["playoffs"],
        "Win division": view["division"],
        "Reach Super Bowl": view["super_bowl"],
        "Win Super Bowl": view["champion"],
    }),
    bars=["Make playoffs", "Win Super Bowl"], plain=["Win division", "Reach Super Bowl"],
    height=35 * len(view) + 40, eliminated=view["eliminated"],
)
if view["eliminated"].any():
    st.markdown(f"{eliminated_badge()} <span class='skol-note'>Can no longer win the Super Bowl.</span>",
                unsafe_allow_html=True)

st.plotly_chart(charts.probability_bars(table, "champion", None, "Chance to win the Super Bowl",
                                        highlight=(VIKINGS,), top=12, labels=True), width="stretch")
footnote(state)
