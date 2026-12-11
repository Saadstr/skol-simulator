import numpy as np
import pandas as pd
import streamlit as st

from src.config import ELIMINATED_RED, VIKINGS
from src.models import MODEL_NAMES
from src.reports import likely_opponents
from ui import charts
from ui.common import (INFO, eliminated_badge, pct, prob_table, sidebar_and_state, simulated_disclaimer,
                       team_label, team_options)

state = sidebar_and_state()
league = state.league
ctx = state.ctx

opts = team_options(league, VIKINGS)
team = st.selectbox("Team", opts, format_func=lambda t: team_label(league, t), key="team_page_team")
ti = state.team_index(team)
st.title(league.names[ti])

summary = state.summary()
table = state.table().set_index("team")
row = table.loc[team]

out = bool(row["eliminated"])
if out:
    knocked_out = row["playoffs"] > 0
    st.markdown(
        f"<div class='skol-banner' style='border-left-color:{ELIMINATED_RED}'>{eliminated_badge()} "
        f"<b style='color:{ELIMINATED_RED}'>{league.names[ti]} can no longer win the Super Bowl.</b> "
        + ("They have been knocked out of the playoffs." if knocked_out else
           "Even winning every remaining game cannot get them into the playoffs.")
        + "</div>", unsafe_allow_html=True)
    st.write("")


def out_metric(col, label, value):
    """A metric that turns into a red 'Eliminated' card once the team cannot get there."""
    if not (out and value <= 0):
        return False
    kw = {"delta_color": "inverse", **({"delta_arrow": "off"} if "delta_arrow" in INFO else {})}
    col.metric(label, "0%", "Eliminated", **kw)  # inverse colouring shows a text delta in red
    return True


c = st.columns(6)
c[0].metric("Current record", row["record"])
c[1].metric("Expected final", f"{row['exp_wins']:.1f}-{row['exp_losses']:.1f}")
if not out_metric(c[2], "Playoffs", row["playoffs"]):
    c[2].metric("Playoffs", pct(row["playoffs"]), f"± {1.96 * row['playoffs_se'] * 100:.1f} pts", **INFO)
if not out_metric(c[3], "Win division", row["division"]):
    c[3].metric("Win division", pct(row["division"]))
if not out_metric(c[4], "Reach Super Bowl", row["super_bowl"]):
    c[4].metric("Reach Super Bowl", pct(row["super_bowl"]))
if not out_metric(c[5], "Win Super Bowl", row["champion"]):
    c[5].metric("Win Super Bowl", pct(row["champion"]), f"± {1.96 * row['champion_se'] * 100:.2f} pts",
                **INFO)
simulated_disclaimer(summary)

left, right = st.columns([3, 2])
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
            win = (1 - q) * (p if home else 1 - p)
            loc = rg.loc[g, "location"]
            rows.append({
                "Week": int(s.week[g]),
                "Date": pd.Timestamp(rg.loc[g, "gameday"]).strftime("%b %d"),
                "Opponent": ("vs " if home else "@ ") + league.teams[opp] + (" (neutral)" if loc == "Neutral" else ""),
                "Opp. record": table.loc[league.teams[opp], "record"],
                "Win": win, "Tie": q, "Loss": 1 - win - q,
            })
        sdf = pd.DataFrame(rows)
        prob_table(sdf, bars=["Win"], plain=["Tie", "Loss"])
        st.caption(f"Expected wins in remaining games: {sdf['Win'].sum():.2f}. Probabilities from the "
                   f"{MODEL_NAMES[state.model]} model with team strength as of today.")
with right:
    st.subheader("Potential playoff opponents")
    opp = likely_opponents(summary, league, ti)
    if opp.empty:
        st.info("This team does not reach the playoffs in any simulated season.")
    else:
        opp["Super Bowl meetings %"] = opp["Super Bowl meetings %"] / 100
        prob_table(opp.round({"Meetings per 100 seasons": 1}), bars=["Share of playoff runs"],
                   plain=["Super Bowl meetings %"])
        st.caption("Meetings per 100 simulated seasons, across all postseason rounds. Share of playoff runs: "
                   "how often they meet at some point, given this team makes the playoffs.")
    st.subheader("Seed probabilities")
    seeds = pd.DataFrame({"Seed": [f"#{k}" for k in range(1, 8)] + ["Out"],
                          "Probability": [row[f"seed_{k}"] for k in range(1, 8)] + [row["miss_playoffs"]]})
    prob_table(seeds, bars=["Probability"])

a, b = st.columns(2)
a.plotly_chart(charts.win_distribution(summary, ti), width="stretch")
b.plotly_chart(charts.champ_by_record(summary, ti), width="stretch")
st.caption(f"Most likely final record: {row['modal_record']} ({pct(row['modal_record_prob'])} of simulations).")

st.subheader("Elo rating history")
hist = ctx.fb.elo.history
cc1, cc2 = st.columns([3, 1])
compare = cc1.multiselect("Compare with", [t for t in sorted(league.teams) if t != team], max_selections=3)
first = int(hist["season"].min())
start = cc2.slider("From season", first, state.data.current_season, max(first, state.data.current_season - 9))
st.plotly_chart(charts.elo_history(hist, [team] + compare, dict(zip(league.teams, league.names)), start),
                width="stretch")
st.caption(f"Elo: every franchise starts at 1500 in {first}; K={state.models.elo_params.k:g}, home edge "
           f"{state.models.elo_params.hfa:g}, {state.models.elo_params.revert:.0%} offseason regression to 1500. "
           f"Current rating: {ctx.fb.elo.current_rating(team, state.data.current_season):.0f}.")
qb_id, qb_name, qb_val = ctx.fb.current_qb(team)
if qb_name:
    st.caption(f"Most recent starting QB in the data: {qb_name} (shrunk EPA/dropback {qb_val:+.3f}).")
