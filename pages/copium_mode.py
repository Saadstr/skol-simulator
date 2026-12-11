import random

import numpy as np
import streamlit as st

from src.config import ELIMINATED_RED, GOLD, PURPLE, PURPLE_LIGHT, VIKINGS
from src.models import MODEL_NAMES
from src.copium import LOADING_MESSAGES, REALITY_CHECK, copium_index, drought, journey, simulate_until
from ui.common import INFO, eliminated_badge, fmt_record, pct, sidebar_and_state, team_label, team_options

state = sidebar_and_state()
league, ctx = state.league, state.ctx
summary = state.summary()
inp = ctx.inputs(state.model)

team = st.selectbox("Pick your source of emotional damage", team_options(league, VIKINGS),
                    format_func=lambda t: team_label(league, t), key="copium_team")
vi = state.team_index(team)
full_name = league.names[vi]
nicks = dict(zip(state.data.teams["team_abbr"], state.data.teams.get("team_nick", state.data.teams["team_abbr"])))
nick = str(nicks.get(team) or full_name.split()[-1])
city = full_name[: -len(nick)].strip() or team

p_sb = float(summary.reach[vi, 5])
se = float(summary.se(np.array([p_sb]))[0])
cidx, ctext = copium_index(p_sb)
dr = drought(state.data.schedules, state.data.current_season, team)
eliminated = bool(ctx.eliminated()[vi])
knocked_out = eliminated and summary.reach[vi, 1] > 0

st.markdown(
    f"""
<style>
  div.stButton > button[kind="primary"] {{ background:{PURPLE}; border:2px solid {GOLD}; color:{GOLD};
      font-size:1.25rem; font-weight:700; padding:.9rem 1.2rem; letter-spacing:.02em; }}
  div.stButton > button[kind="primary"]:hover {{ background:{PURPLE_LIGHT}; color:#fff; }}
  div.stButton > button[kind="primary"]:disabled {{ opacity:.4; cursor:not-allowed; background:{PURPLE}; color:{GOLD}; }}
  .skol-big {{ font-size:2.4rem; font-weight:800; color:{GOLD}; letter-spacing:.02em; line-height:1.1; }}
  .skol-sub {{ font-size:1.25rem; color:#ECE8F4; margin-top:.4rem; }}
</style>""",
    unsafe_allow_html=True,
)
st.title(f"{nick} Copium Mode")
st.caption("An entertainment layer on top of the real model. Nothing here changes a single probability. "
           "Built for Vikings fans, open to every fan base that needs it.")
if eliminated:
    st.markdown(f"{eliminated_badge()} <span style='color:{ELIMINATED_RED}'>The {full_name} can no longer win "
                f"the Super Bowl.</span>", unsafe_allow_html=True)

m = st.columns(4)
if eliminated:
    m[0].metric("Super Bowl probability", "0%", "Eliminated", delta_color="inverse",
                **({"delta_arrow": "off"} if "delta_arrow" in INFO else {}))
else:
    m[0].metric("Super Bowl probability", pct(p_sb, 2), f"± {196 * se:.2f} pts (95%)", **INFO)
m[1].metric("Copium Index", f"{cidx:.1f}", ctext, **INFO,
            help="Entertainment only: 100 minus the Super Bowl win probability in percent.")
if dr["ever_won"]:
    since_txt = f"seasons since the {dr['titles'][-1]} title"
    why = f"last Super Bowl title: the {dr['titles'][-1]} season"
else:
    since_txt = f"completed seasons since {dr['since']} without a title"
    why = f"no Super Bowl title since the franchise began in {dr['since']}" + (
        " (the first Super Bowl was played after the 1966 season)" if dr["since"] < 1966 else "")
m[2].metric("Championship drought", f"{dr['seasons']} seasons", since_txt, **INFO,
            help=f"Completed seasons without a Super Bowl title: {why}, counted through the {dr['last_complete']} "
                 "season. Super Bowls before 1999 come from a historical table; later ones from nflverse data.")
damage_main = int(summary.n - summary.round_counts[vi, 5])
m[3].metric("Emotional Damage Counter", f"{damage_main:,}", f"of {summary.n:,} simulated seasons", **INFO,
            help=f"Simulated seasons in which the {nick} did not win the Super Bowl. A humorous simulation "
                 "statistic, not a psychological measurement.")
st.caption("Copium Index scale: 0-25 This might actually be our year · 25-50 Cautiously delusional · "
           "50-75 The annual tradition continues · 75-90 Advanced statistical denial · 90-100 Certified Minnesota "
           "sports fan. The Emotional Damage Counter is a humorous simulation statistic, not a psychological "
           "measurement.")

st.divider()
c1, c2 = st.columns([2, 1])
max_sims = c2.select_slider("Give up after", options=[10_000, 50_000, 100_000, 250_000, 1_000_000], value=250_000,
                            format_func=lambda n: f"{n:,} seasons")
if "copium_runs" not in st.session_state:
    st.session_state.copium_runs = 0
    st.session_state.copium_damage = {}
button_label = f"Simulate Until the {nick} Win"
if eliminated:
    c1.button(button_label, type="primary", disabled=True, width="stretch")
    reason = ("they have already been knocked out of the playoffs" if knocked_out else
              "even winning every remaining game cannot get them into the playoffs")
    c1.error(f"The {nick} are mathematically eliminated: {reason}. No simulated universe can help. "
             "There is always next year.")
    go = False
else:
    go = c1.button(button_label, type="primary", width="stretch")
    expected = 1 / p_sb if p_sb > 0 else float("inf")
    c1.caption(f"Each simulated season is an independent draw from the {MODEL_NAMES[state.model]} model. Expected wait: about "
               f"{expected:,.0f} seasons." if p_sb > 0 else
               f"The {nick} did not win a title in any of the main simulation's seasons, so this may take a while.")


def confetti() -> None:
    rnd = random.Random(7)
    pieces = []
    for i in range(140):
        color = GOLD if i % 2 else PURPLE_LIGHT
        left = rnd.uniform(0, 100)
        delay = rnd.uniform(0, 1.6)
        dur = rnd.uniform(2.6, 4.2)
        size = rnd.uniform(6, 11)
        rot = rnd.randint(0, 360)
        pieces.append(f"<i style='left:{left:.1f}vw;background:{color};width:{size:.0f}px;height:{size * 0.45:.0f}px;"
                      f"animation-delay:{delay:.2f}s;animation-duration:{dur:.2f}s;transform:rotate({rot}deg)'></i>")
    st.markdown(
        "<style>.skol-confetti{position:fixed;inset:0;pointer-events:none;z-index:9999;overflow:hidden}"
        ".skol-confetti i{position:absolute;top:-20px;opacity:.95;border-radius:1px;"
        "animation-name:skolfall;animation-timing-function:linear;animation-fill-mode:forwards}"
        "@keyframes skolfall{0%{transform:translateY(-20px) rotate(0)}"
        "100%{transform:translateY(105vh) rotate(720deg);opacity:.9}}</style>"
        f"<div class='skol-confetti'>{''.join(pieces)}</div>",
        unsafe_allow_html=True,
    )


if go:
    st.session_state.copium_runs += 1
    run_seed = state.seed + 1000 * st.session_state.copium_runs
    counter = st.empty()
    msgs = LOADING_MESSAGES[:]
    random.Random(run_seed).shuffle(msgs)

    def on_batch(done):
        msg = msgs[(done // 2000) % len(msgs)]
        counter.markdown(f"<div class='skol-banner'><span class='skol-big'>{done:,}</span> "
                         f"<span class='skol-note'>seasons simulated, zero parades</span><br>{msg}</div>",
                         unsafe_allow_html=True)

    on_batch(0)
    res = simulate_until(inp, vi, max_sims=max_sims, seed=run_seed, batch_size=2000, on_batch=on_batch)
    counter.empty()
    st.session_state.copium_damage[team] = st.session_state.copium_damage.get(team, 0) + res.failures
    st.session_state.copium_last = (res, run_seed, team, state.model)

last = st.session_state.get("copium_last")
if last and last[2] == team and last[3] == state.model:
    res, run_seed = last[0], last[1]
    if res.found:
        if go:
            confetti()
        j = journey(inp, ctx.reg_games, res.season, vi)
        st.markdown(
            f"<div class='skol-banner'><div class='skol-big'>THE {nick.upper()} HAVE WON THE SUPER BOWL</div>"
            f"<div class='skol-sub'>It only took {res.sims_run:,} alternate realit{'y' if res.sims_run == 1 else 'ies'}."
            f"</div></div>",
            unsafe_allow_html=True,
        )
        k = st.columns(6)
        k[0].metric("Simulations required", f"{res.sims_run:,}")
        k[1].metric("Unsuccessful seasons first", f"{res.failures:,}")
        k[2].metric("Final record", fmt_record(*j["record"]))
        k[3].metric("Playoff seed", f"#{j['seed']}")
        k[4].metric("Super Bowl opponent", j["sb_opponent"] or "-")
        k[5].metric("Actual title probability", pct(p_sb, 2))
        a, b = st.columns([2, 3])
        a.markdown("**The playoff journey**")
        a.dataframe(j["playoffs"], hide_index=True, width="stretch")
        b.markdown("**Regular season in this universe**")
        b.dataframe(j["regular_season"], hide_index=True, width="stretch", height=420)
        st.caption(f"Universe seed {run_seed}. Games marked Played are real results; the rest were simulated.")
    else:
        st.markdown(
            f"<div class='skol-banner'><div class='skol-big'>{res.sims_run:,} universes. No parade.</div>"
            f"<div class='skol-sub'>We searched {res.sims_run:,} alternate realities and the {nick} did not win the "
            f"Super Bowl in any of them. The kicker has been notified. Try again, or raise the limit and lower "
            f"your expectations.</div></div>",
            unsafe_allow_html=True,
        )
    st.metric(f"Emotional Damage Counter ({nick}, this session)", f"{st.session_state.copium_damage.get(team, 0):,}",
              "seasons without a title across your Copium searches", **INFO,
              help="A humorous simulation statistic, not a psychological measurement.")

st.divider()
st.markdown(f"<div class='skol-banner'><b>Reality check.</b> \"{REALITY_CHECK.replace('Vikings', nick)}\"</div>",
            unsafe_allow_html=True)
p_txt = f"{p_sb:.4f}" if p_sb > 0 else "≈0"
st.markdown(
    f"""
Searching until a success appears is a **conditional selection process**. If the model gives {city} a title
probability *p* ≈ {p_txt}, the number of seasons needed before the first title is a geometric random variable
with mean 1/*p*. Every universe that ends in a parade was always going to show up eventually; finding one
says nothing new about *p*. The search simply throws away every season that did not go our way, which
is the statistical definition of copium. The probability shown above comes from the full, unfiltered simulation.
"""
)
