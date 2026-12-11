import numpy as np
import pandas as pd
import streamlit as st

from src.config import VIKINGS
from src.reports import decode_bracket, likely_opponents, most_likely_outcomes_bracket
from ui import charts
from ui.common import (INFO, app_state, fmt_record, pct, prob_table, simulated_disclaimer, team_label,
                       team_options)

state = app_state()
league, ctx = state.league, state.ctx
inp = ctx.inputs(state.model)
summary = state.summary()

st.title("Simulated Seasons")
simulated_disclaimer(summary)

tab_mode, tab_greedy, tab_sample, tab_team = st.tabs(
    ["Most common bracket", "Favorite-in-every-game bracket", "Inspect a simulated season", "Team outcomes"]
)

with tab_mode:
    key, count = summary.most_common_bracket()
    br = decode_bracket(key)
    seedings: dict[bytes, int] = {}
    for k, c in summary.bracket_counts.items():
        seedings[k[:14]] = seedings.get(k[:14], 0) + c
    seed_count = seedings.get(bytes(np.asarray(key[:14], dtype=np.uint8)), 0)
    st.markdown(
        f"<div class='skol-banner'>This exact bracket (all 14 seeds and every winner) happened in "
        f"<b>{count:,}</b> of {summary.n:,} simulated seasons ({pct(count / summary.n, 3)}). It is the single "
        f"most frequent complete outcome, but {len(summary.bracket_counts):,} distinct brackets appeared. Its "
        f"seeding alone occurred in {pct(seed_count / summary.n)} of seasons; the most common seeding overall "
        f"occurred in {pct(max(seedings.values()) / summary.n)}.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(charts.bracket_figure(br, league, inp.p_home_site, inp.p_neutral,
                                          "Most common simulated bracket"), width="stretch")

with tab_greedy:
    gb = most_likely_outcomes_bracket(summary, inp)
    st.markdown(
        "<div class='skol-banner'>Built piece by piece, <b>not</b> a simulated season: each seed goes to the team "
        "most likely to hold it, and each game goes to the favorite. Every piece is individually likely, but "
        "the whole may be less common than the most common simulated bracket.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(charts.bracket_figure(gb, league, inp.p_home_site, inp.p_neutral,
                                          "Bracket from individually most likely outcomes"), width="stretch")
    champ = gb["champion"]
    st.metric("Champion (favorite in every game)", league.names[champ],
              f"simulated title probability {pct(summary.reach[champ, 5])}", **INFO)

with tab_sample:
    n = len(summary.samples)
    st.caption(f"The first {n} simulated seasons are kept for inspection (same seed = same seasons).")
    i = st.number_input("Simulated season #", 1, n, 1) - 1
    smp = summary.samples[i]
    sb = {k: smp[k] for k in ("seeds", "wc_win", "div_win", "conf_win", "champion")}
    st.plotly_chart(charts.bracket_figure(sb, league, inp.p_home_site, inp.p_neutral,
                                          f"Simulated season #{i + 1}: champion {league.teams[smp['champion']]}"),
                    width="stretch")
    cols = st.columns(2)
    for c, name in ((0, "AFC"), (1, "NFC")):
        teams = np.flatnonzero(league.conf == c)
        seeds = list(smp["seeds"][c])
        rows = [{"Team": league.teams[t], "Division": league.div_names[league.div[t]].split()[1],
                 "Record": fmt_record(smp["W"][t], smp["L"][t], smp["T"][t]),
                 "Seed": seeds.index(t) + 1 if t in seeds else None,
                 "_w": smp["W"][t] + 0.5 * smp["T"][t]} for t in teams]
        df = pd.DataFrame(rows).sort_values(["Seed", "_w"], ascending=[True, False], na_position="last")
        cols[c].markdown(f"**{name} final standings**")
        cols[c].dataframe(df.drop(columns="_w"), hide_index=True, width="stretch",
                          column_config={"Seed": st.column_config.NumberColumn(format="%d")})
    st.caption("Seeds come from the full NFL tiebreaking procedure applied to this season's simulated results.")

with tab_team:
    team = st.selectbox("Team", team_options(league, VIKINGS), format_func=lambda t: team_label(league, t),
                        key="sim_team")
    ti = league.index[team]
    a, b = st.columns(2)
    with a:
        st.markdown("**Most likely playoff opponents**")
        opp = likely_opponents(summary, league, ti)
        if opp.empty:
            st.info("This team does not reach the playoffs in any simulated season.")
        else:
            opp["Super Bowl meetings %"] = opp["Super Bowl meetings %"] / 100
            prob_table(opp.round({"Meetings per 100 seasons": 1}), bars=["Share of playoff runs"],
                       plain=["Super Bowl meetings %"])
            st.caption("Meetings per 100 simulated seasons across all postseason rounds; share of playoff runs is "
                       "how often they meet, given this team makes the playoffs.")
    with b:
        st.plotly_chart(charts.champ_by_record(summary, ti), width="stretch")
    st.plotly_chart(charts.win_distribution(summary, ti), width="stretch")
