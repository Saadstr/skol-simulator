import numpy as np
import pandas as pd
import streamlit as st

from src.config import VIKINGS
from src.scenarios import clean_forced, compare
from ui.common import (INFO, app_state, cached_simulation, footnote, pct, prob_table, team_label, team_options)

state = app_state()
league, ctx = state.league, state.ctx
s = ctx.sched
rg = ctx.reg_games
remaining = np.flatnonzero(~s.completed)

st.title("What If")
st.markdown("<div class='skol-lead'>Pick winners for upcoming games and see how the playoff race changes.</div>",
            unsafe_allow_html=True)
if len(remaining) == 0:
    st.info("The regular season is complete: there are no games left to pick.")
    st.stop()

OPTIONS = ["sim", "away", "home", "tie"]


def key(gid):
    return f"force_{gid}"


def set_team_games(team_idx, outcome):
    for g in remaining:
        if s.home[g] == team_idx or s.away[g] == team_idx:
            home = s.home[g] == team_idx
            win = outcome == "win"
            st.session_state[key(s.game_id[g])] = "home" if home == win else "away"


def reset():
    for g in remaining:
        st.session_state[key(s.game_id[g])] = "sim"


c1, c2, c3, c4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
focus = c1.selectbox("Team", team_options(league, VIKINGS), format_func=lambda t: team_label(league, t),
                     key="scenario_focus")
fi = state.team_index(focus)
c2.button("Win out", on_click=set_team_games, args=(fi, "win"), width="stretch")
c3.button("Lose out", on_click=set_team_games, args=(fi, "loss"), width="stretch")
c4.button("Reset", on_click=reset, type="primary", width="stretch")
show_all = st.toggle("Show every game, not just this team's", value=False)

inp = ctx.inputs(state.model)
for wk in sorted(set(s.week[remaining])):
    games = [g for g in remaining if s.week[g] == wk and (show_all or fi in (s.home[g], s.away[g]))]
    if not games:
        continue
    n_locked = sum(st.session_state.get(key(s.game_id[g]), "sim") != "sim" for g in games)
    with st.expander(f"Week {wk}" + (f" · {n_locked} picked" if n_locked else ""),
                     expanded=not show_all or n_locked > 0):
        for g in games:
            h, a = league.teams[s.home[g]], league.teams[s.away[g]]
            labels = {"sim": "Undecided", "away": f"{a} win", "home": f"{h} win", "tie": "Tie"}
            col1, col2 = st.columns([1, 2])
            col1.markdown(f"**{a} at {h}**  \n<span class='skol-note'>{pd.Timestamp(rg.loc[g, 'gameday']):%a %b %d}"
                          f" · {h} {inp.p_home[g]:.0%} to win</span>", unsafe_allow_html=True)
            col2.radio(f"{a} at {h}", OPTIONS, format_func=labels.get, horizontal=True, key=key(s.game_id[g]),
                       label_visibility="collapsed")

forced = clean_forced(s, {s.game_id[g]: st.session_state.get(key(s.game_id[g]), "sim") for g in remaining})
st.divider()
if not forced:
    st.info("Pick a winner for any game above to see the impact.")
    st.stop()

pos = {gid: i for i, gid in enumerate(s.game_id)}
picked = []
for gid, v in forced.items():
    g = pos[gid]
    h, a = league.teams[s.home[g]], league.teams[s.away[g]]
    picked.append(f"Wk {s.week[g]}: " + {"home": f"{h} beat {a}", "away": f"{a} beat {h}", "tie": f"{a} tie {h}"}[v])

base = state.summary()
scen = cached_simulation(ctx, state.model, state.n_sims, state.seed, forced, label="Simulating your picks")
cmp = compare(base, scen, league)
row = cmp.set_index("team").loc[focus]

st.subheader(f"Impact on the {league.names[fi]}")
st.caption((f"If {', '.join(sorted(picked))}. " if len(picked) <= 4 else f"With your {len(picked)} picks. ")
           + "These are conditional probabilities: they assume your picks happen.")


def seed_text(v):
    return "Out" if v == 0 else f"#{int(v)}"


m = st.columns(3)
m[0].metric("Make playoffs", pct(row["playoff_after"]),
            f"{row['playoff_delta_pp']:+.1f} pts (was {pct(row['playoff_before'])})", **INFO)
m[1].metric("Win Super Bowl", pct(row["sb_after"], 2),
            f"{row['sb_delta_pp']:+.2f} pts (was {pct(row['sb_before'], 2)})", **INFO)
m[2].metric("Most likely seed", seed_text(row["modal_seed_after"]), f"was {seed_text(row['modal_seed_before'])}",
            **INFO)

st.subheader("Teams most affected")
top = cmp[cmp["team"] != focus].head(10)
prob_table(
    pd.DataFrame({
        "Team": [league.names[league.index[t]] for t in top["team"]],
        "Playoffs before": top["playoff_before"], "Playoffs after": top["playoff_after"],
        "Change (pts)": top["playoff_delta_pp"].round(1),
        "Super Bowl before": top["sb_before"], "Super Bowl after": top["sb_after"],
    }),
    bars=["Playoffs after"], plain=["Playoffs before", "Super Bowl before", "Super Bowl after"],
)
footnote(state)
