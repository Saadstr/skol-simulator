import pandas as pd
import streamlit as st

from ui.common import app_state, updated_text

state = app_state()
league = state.league
table = state.table()

st.title("Standings")
st.markdown(f"<div class='skol-lead'>Actual results of completed {state.data.current_season} regular-season "
            f"games. Updated {updated_text(state)}.</div>", unsafe_allow_html=True)

for conf in ("AFC", "NFC"):
    st.subheader(conf)
    cols = st.columns(2)
    divs = [d for d in league.div_names if d.startswith(conf)]
    for i, d in enumerate(divs):
        t = table[table["division_name"] == d].sort_values(["pct", "diff"], ascending=False)
        cols[i % 2].markdown(f"**{d}**")
        cols[i % 2].dataframe(
            pd.DataFrame({"Team": t["name"], "W": t["w"], "L": t["l"], "T": t["t"], "Pct": t["pct"].round(3),
                          "PF": t["pf"], "PA": t["pa"], "Diff": t["diff"]}),
            hide_index=True, width="stretch",
        )
st.caption("Teams are listed by winning percentage, then point differential. Official tiebreakers decide the "
           "final seeding; see Data > Projections.")
