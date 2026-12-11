import numpy as np
import pandas as pd
import streamlit as st

from src.config import VIKINGS
from src.scenarios import clean_forced, compare
from ui import charts
from ui.common import (INFO, cached_simulation, pct, prob_table, sidebar_and_state, simulated_disclaimer, team_label,
                       team_options)

state = sidebar_and_state()
league, ctx = state.league, state.ctx
s = ctx.sched
rg = ctx.reg_games
remaining = np.flatnonzero(~s.completed)

st.title("What-If Scenario Builder")
st.markdown(
    "<div class='skol-banner'>Lock the result of any remaining game. Every locked result is applied in "
    "<b>every</b> simulated season, so the numbers below are <b>conditional probabilities</b>: "
    "what happens <i>if</i> those results occur. Unlocked games are simulated normally. Both runs share the "
    "same seed so the differences reflect your scenario, not random noise.</div>",
    unsafe_allow_html=True,
)
if len(remaining) == 0:
    st.info("The regular season is complete: there are no games left to lock.")
    st.stop()

OPTIONS = ["sim", "away", "home", "tie"]


def key(gid):
    return f"force_{gid}"


def set_team_games(team_idx, outcome):
    for g in remaining:
        if s.home[g] == team_idx or s.away[g] == team_idx:
            home = s.home[g] == team_idx
            if outcome == "win":
                st.session_state[key(s.game_id[g])] = "home" if home else "away"
            else:
                st.session_state[key(s.game_id[g])] = "away" if home else "home"


def reset():
    for g in remaining:
        st.session_state[key(s.game_id[g])] = "sim"


focus = st.selectbox("Focus team", team_options(league, VIKINGS), format_func=lambda t: team_label(league, t),
                     key="scenario_focus")
fi = state.team_index(focus)
b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
b1.button(f"{focus} win out", on_click=set_team_games, args=(fi, "win"), width="stretch")
b2.button(f"{focus} lose out", on_click=set_team_games, args=(fi, "loss"), width="stretch")
b3.button("Reset all", on_click=reset, type="primary", width="stretch")
show_all = b4.toggle("Show every remaining game (not just the focus team's)", value=False)

weeks = sorted(set(s.week[remaining]))
for wk in weeks:
    games = [g for g in remaining if s.week[g] == wk and (show_all or fi in (s.home[g], s.away[g]))]
    if not games:
        continue
    n_locked = sum(st.session_state.get(key(s.game_id[g]), "sim") != "sim" for g in games)
    with st.expander(f"Week {wk}" + (f" · {n_locked} locked" if n_locked else ""),
                     expanded=not show_all or n_locked > 0):
        for g in games:
            h, a = league.teams[s.home[g]], league.teams[s.away[g]]
            labels = {"sim": "Simulate", "away": f"{a} win", "home": f"{h} win", "tie": "Tie"}
            p = ctx.inputs(state.model).p_home[g]
            col1, col2 = st.columns([1, 3])
            col1.markdown(f"**{a} @ {h}**  \n<span class='skol-note'>{pd.Timestamp(rg.loc[g, 'gameday']):%a %b %d}"
                          f" · model: {h} {p:.0%}</span>", unsafe_allow_html=True)
            col2.radio(f"{a} at {h}", OPTIONS, format_func=labels.get, horizontal=True, key=key(s.game_id[g]),
                       label_visibility="collapsed")

forced = clean_forced(s, {s.game_id[g]: st.session_state.get(key(s.game_id[g]), "sim") for g in remaining})
st.divider()
if not forced:
    st.info("No results locked yet. Pick outcomes above to compare against the original simulation.")
    st.stop()

pos = {gid: i for i, gid in enumerate(s.game_id)}
locked = []
for gid, v in forced.items():
    g = pos[gid]
    h, a = league.teams[s.home[g]], league.teams[s.away[g]]
    locked.append(f"Wk {s.week[g]}: " + {"home": f"{h} beat {a}", "away": f"{a} beat {h}", "tie": f"{a} tie {h}"}[v])
st.markdown(f"**{len(forced)} locked result{'s' if len(forced) != 1 else ''}:** " + " · ".join(sorted(locked)))

base = state.summary()
scen = cached_simulation(ctx, state.model, state.n_sims, state.seed, forced, label="Simulating your scenario")
cmp = compare(base, scen, league)
row = cmp.set_index("team").loc[focus]

st.subheader(f"{league.names[fi]}: original vs. scenario")
st.caption("Scenario values are conditional on the locked results.")
m = st.columns(5)
m[0].metric("Playoffs (original)", pct(row["playoff_before"]))
m[1].metric("Playoffs (scenario)", pct(row["playoff_after"]), f"{row['playoff_delta_pp']:+.1f} pts")
m[2].metric("Win Super Bowl (original)", pct(row["sb_before"], 2))
m[3].metric("Win Super Bowl (scenario)", pct(row["sb_after"], 2), f"{row['sb_delta_pp']:+.2f} pts")
m[4].metric("Most likely seed", "Out" if row["modal_seed_after"] == 0 else f"#{int(row['modal_seed_after'])}",
            "was " + ("out" if row["modal_seed_before"] == 0 else f"#{int(row['modal_seed_before'])}"),
            **INFO)

seed_cmp = pd.DataFrame({
    "Seed": [f"#{k}" for k in range(1, 8)] + ["Out"],
    "Original": list(base.seed_counts[fi, 1:] / base.n) + [base.seed_counts[fi, 0] / base.n],
    "Scenario": list(scen.seed_counts[fi, 1:] / scen.n) + [scen.seed_counts[fi, 0] / scen.n],
})
seed_cmp["Change (pts)"] = 100 * (seed_cmp["Scenario"] - seed_cmp["Original"])
c1, c2 = st.columns([2, 3])
with c1:
    st.markdown("**Seeding change**")
    prob_table(seed_cmp.round({"Change (pts)": 1}), bars=["Scenario"], plain=["Original"])
with c2:
    st.plotly_chart(charts.scenario_dumbbell(cmp, "playoff_before", "playoff_after",
                                             "Playoff probability: most affected teams"), width="stretch")

st.subheader("Teams most affected by this scenario")
top = cmp.head(15)
prob_table(
    pd.DataFrame({
        "Team": top["team"], "Playoffs before": top["playoff_before"], "Playoffs after": top["playoff_after"],
        "Δ playoffs (pts)": top["playoff_delta_pp"].round(1), "Division before": top["division_before"],
        "Division after": top["division_after"], "SB before": top["sb_before"], "SB after": top["sb_after"],
        "Δ SB (pts)": top["sb_delta_pp"].round(2),
    }),
    plain=["Playoffs before", "Playoffs after", "Division before", "Division after", "SB before", "SB after"],
)
st.plotly_chart(charts.scenario_dumbbell(cmp.sort_values("sb_delta_pp", key=abs, ascending=False), "sb_before",
                                         "sb_after", "Super Bowl win probability: most affected teams", top=10)
                .update_xaxes(range=None, rangemode="tozero"), width="stretch")
simulated_disclaimer(scen)
