import numpy as np
import pandas as pd
import streamlit as st

from src.config import ELIMINATED_RED, VIKINGS
from ui import charts
from ui.common import INFO, app_state, eliminated_badge, footnote, pct, prob_table, team_label, team_options

state = app_state()
league, ctx = state.league, state.ctx

team = st.selectbox("Team", team_options(league, VIKINGS), format_func=lambda t: team_label(league, t),
                    key="team_page_team", label_visibility="collapsed")
ti = state.team_index(team)
summary = state.summary()
table = state.table().set_index("team")
row = table.loc[team]
out = bool(row["eliminated"])

st.title(league.names[ti])
st.markdown(f"<div class='skol-lead'>{row['record']} · {row['division_name']}</div>", unsafe_allow_html=True)
if out:
    reason = ("Knocked out of the playoffs." if row["playoffs"] > 0 else
              "Even winning every remaining game cannot get them into the playoffs.")
    st.markdown(f"{eliminated_badge()} <span style='color:{ELIMINATED_RED}'>Can no longer win the Super Bowl. "
                f"{reason}</span>", unsafe_allow_html=True)
    st.write("")


def card(col, label, value):
    if out and value <= 0:
        kw = {"delta_color": "inverse", **({"delta_arrow": "off"} if "delta_arrow" in INFO else {})}
        col.metric(label, "0%", "Eliminated", **kw)  # inverse colouring shows a text delta in red
    else:
        col.metric(label, pct(value))


c = st.columns(5)
c[0].metric("Projected record", f"{row['exp_wins']:.0f}-{row['exp_losses']:.0f}")
card(c[1], "Make playoffs", row["playoffs"])
card(c[2], "Win division", row["division"])
card(c[3], "Reach Super Bowl", row["super_bowl"])
card(c[4], "Win Super Bowl", row["champion"])

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Remaining schedule")
    s = ctx.sched
    inp = ctx.inputs(state.model)
    mine = np.flatnonzero(((s.home == ti) | (s.away == ti)) & ~s.completed)
    if len(mine) == 0:
        st.info("No regular-season games remain.")
    else:
        rg = ctx.reg_games
        rows = []
        for g in mine:
            home = s.home[g] == ti
            opp = s.away[g] if home else s.home[g]
            p, q = inp.p_home[g], inp.p_tie[g]
            rows.append({
                "Week": int(s.week[g]),
                "Date": pd.Timestamp(rg.loc[g, "gameday"]).strftime("%b %d"),
                "Opponent": ("vs " if home else "at ") + league.names[opp],
                "Their record": table.loc[league.teams[opp], "record"],
                "Win chance": (1 - q) * (p if home else 1 - p),
            })
        prob_table(pd.DataFrame(rows), bars=["Win chance"])
with right:
    st.subheader("Playoff seed")
    seeds = pd.DataFrame({"Seed": [f"#{k}" for k in range(1, 8)] + ["Miss playoffs"],
                          "Chance": [row[f"seed_{k}"] for k in range(1, 8)] + [row["miss_playoffs"]]})
    prob_table(seeds, bars=["Chance"])

st.plotly_chart(charts.win_distribution(summary, ti), width="stretch")
st.caption(f"Most likely final record: {row['modal_record']}.")
footnote(state)
