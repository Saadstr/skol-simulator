import numpy as np
import pandas as pd
import streamlit as st

from src.config import VIKINGS
from src.models import MODEL_NAMES
from ui import charts
from ui.common import INFO, eliminated_badge, pct, prob_table, sidebar_and_state, simulated_disclaimer

state = sidebar_and_state()
league = state.league
st.title("League Overview")

summary = state.summary()
table = state.table()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Season", state.data.current_season)
c2.metric("Next week", state.current_week or "Done")
c3.metric("Games remaining", state.games_remaining)
c4.metric("Simulations", f"{summary.n:,}")
c5.metric("Model", MODEL_NAMES[state.model].split(" (")[0])
simulated_disclaimer(summary)

# ----------------------------------------------------------------------------- filters
f1, f2, f3 = st.columns([1, 2, 3])
conf = f1.selectbox("Conference", ["All", "AFC", "NFC"])
divs = [d for d in league.div_names if conf == "All" or d.startswith(conf)]
div_sel = f2.multiselect("Division", divs, placeholder="All divisions")
team_sel = f3.multiselect("Teams", sorted(league.teams), placeholder="All teams")
view = table.copy()
if conf != "All":
    view = view[view["conf"] == conf]
if div_sel:
    view = view[view["division_name"].isin(div_sel)]
if team_sel:
    view = view[view["team"].isin(team_sel)]

tab_proj, tab_now, tab_pic, tab_div, tab_match = st.tabs(
    ["Projections", "Current standings", "Playoff picture", "Division races", "Matchups"]
)

with tab_proj:
    show = view.sort_values(["champion", "playoffs"], ascending=False)
    out = pd.DataFrame(
        {
            "Team": show["team"],
            "Record": show["record"],
            "Proj. record": [f"{w:.1f}-{l:.1f}" for w, l in zip(show["exp_wins"], show["exp_losses"])],
            "Most likely": show["modal_record"],
            "Playoffs": show["playoffs"],
            "± (95%)": 1.96 * show["playoffs_se"],
            "Division": show["division"],
            "#1 seed": show["bye"],
            "Conf. title game": show["conference"],
            "Super Bowl": show["super_bowl"],
            "Champion": show["champion"],
        }
    )
    prob_table(out, bars=["Playoffs", "Champion"], plain=["± (95%)", "Division", "#1 seed", "Conf. title game",
                                                         "Super Bowl"], height=min(1200, 35 * len(out) + 40),
               eliminated=show["eliminated"])
    n_out = int(view["eliminated"].sum())
    if n_out:
        st.markdown(
            f"{eliminated_badge()} <span class='skol-note'>{n_out} team{'s' if n_out != 1 else ''} shown in red can "
            f"no longer win the Super Bowl: {', '.join(sorted(view.loc[view['eliminated'], 'team']))}. Mathematically "
            "eliminated (no combination of remaining results gets them in) or knocked out of the playoffs. Teams "
            "showing 0.0% without the tag are still alive; they just never won in these simulations.</span>",
            unsafe_allow_html=True)
    a, b = st.columns(2)
    a.plotly_chart(charts.probability_bars(view, "champion", "champion_se", "Super Bowl win probability",
                                           highlight=(VIKINGS,), top=16), width="stretch")
    b.plotly_chart(charts.probability_bars(view, "playoffs", "playoffs_se", "Playoff probability",
                                           highlight=(VIKINGS,), top=16), width="stretch")

with tab_now:
    st.caption("Actual results of completed regular-season games.")
    cols = st.columns(2)
    for i, d in enumerate([d for d in league.div_names if d in set(view["division_name"])]):
        t = table[table["division_name"] == d].sort_values(["pct", "diff"], ascending=False)
        cols[i % 2].markdown(f"**{d}**")
        cols[i % 2].dataframe(
            pd.DataFrame({"Team": t["name"], "W": t["w"], "L": t["l"], "T": t["t"], "Pct": t["pct"].round(3),
                          "PF": t["pf"], "PA": t["pa"], "Diff": t["diff"]}),
            hide_index=True, width="stretch",
        )

with tab_pic:
    st.caption("Projected seeding: each seed shows the team that holds it most often, with how often. "
               "Below, every team's probability of each seed.")
    for c, name in ((0, "AFC"), (1, "NFC")):
        if conf not in ("All", name):
            continue
        st.subheader(name)
        ct = table[table["conf"] == name].copy()
        seed_cols = [f"seed_{k}" for k in range(1, 8)]
        holders = st.columns(7)
        for k in range(1, 8):
            r = ct.loc[ct[f"seed_{k}"].idxmax()]
            holders[k - 1].metric(f"Seed {k}", r["team"], pct(r[f"seed_{k}"]), **INFO)
        ct = ct.sort_values("playoffs", ascending=False)
        grid = ct[["team", "record"] + seed_cols + ["playoffs"]].rename(
            columns={**{f"seed_{k}": f"#{k}" for k in range(1, 8)}, "team": "Team", "record": "Record",
                     "playoffs": "In"})
        prob_table(grid, bars=["In"], plain=[f"#{k}" for k in range(1, 8)], eliminated=ct["eliminated"])

with tab_div:
    st.caption("Stacked probability of each postseason outcome for every team, by division.")
    cols = st.columns(2)
    shown = [d for d in league.div_names if d in set(view["division_name"])]
    for i, d in enumerate(shown):
        cols[i % 2].plotly_chart(charts.division_projection(table, d), width="stretch")
    dw = table.sort_values("division", ascending=False)
    st.markdown("**Division winner probabilities**")
    dw = dw.sort_values(["division_name"], kind="stable")
    prob_table(pd.DataFrame({"Division": dw["division_name"], "Team": dw["team"], "Win division": dw["division"]}),
               bars=["Win division"], eliminated=dw["eliminated"])

with tab_match:
    inp = state.ctx.inputs(state.model)
    order = list(np.argsort(-inp.p_neutral.mean(axis=1)))
    st.plotly_chart(charts.matchup_heatmap(inp.p_neutral, list(league.teams), order), width="stretch")
    st.caption("Model probabilities for a game played today on a neutral field, teams sorted by average strength.")
