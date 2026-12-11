import numpy as np
import pandas as pd
import streamlit as st

from src.reports import decode_bracket, most_likely_outcomes_bracket
from ui import charts
from ui.common import INFO, fmt_record, pct, sidebar_and_state, simulated_disclaimer

state = sidebar_and_state()
league, ctx = state.league, state.ctx
inp = ctx.inputs(state.model)
summary = state.summary()

st.title("Playoff Bracket")
simulated_disclaimer(summary)

tab_mode, tab_greedy, tab_sample = st.tabs(
    ["Most common complete bracket", "Most likely outcome, game by game", "Inspect simulated seasons"]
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
        f"most frequent complete outcome, but there are millions of possible brackets, so even the most common "
        f"one is rare: {len(summary.bracket_counts):,} distinct brackets appeared. Its seeding alone (the 14 "
        f"teams in their seeds) occurred in {pct(seed_count / summary.n)} of seasons; the most common seeding "
        f"overall occurred in {pct(max(seedings.values()) / summary.n)}.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(charts.bracket_figure(br, league, inp.p_home_site, inp.p_neutral,
                                          "Most common simulated bracket"), width="stretch")
    st.caption("Hover over a game for the model's head-to-head probability. Gold = winner in this bracket.")

with tab_greedy:
    gb = most_likely_outcomes_bracket(summary, inp)
    st.markdown(
        "<div class='skol-banner'>Built piece by piece, <b>not</b> a simulated season: each seed goes to the team "
        "most likely to hold it, and each game goes to the model favourite. Every piece is individually "
        "likely, but the whole thing together may be less common than the bracket on the first tab.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(charts.bracket_figure(gb, league, inp.p_home_site, inp.p_neutral,
                                          "Bracket from individually most likely outcomes"), width="stretch")
    champ = gb["champion"]
    st.metric("Predicted champion (favourite in every game)", league.names[champ],
              f"actual simulated title probability {pct(summary.reach[champ, 5])}", **INFO)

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
