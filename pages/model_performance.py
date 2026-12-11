import pandas as pd
import streamlit as st

from src.config import XGB_TUNE_VALID_SEASONS
from src.feature_engineering import FEATURE_LABELS
from src.models import MODEL_NAMES
from ui import charts
from ui.common import sidebar_and_state

state = sidebar_and_state()
ev = state.models.evaluation
models = ["elo", "logreg", "xgboost", "ensemble"]
seasons = ev["complete_backtest_seasons"]

st.title("Model Performance")
st.markdown(
    f"All numbers are **out of sample**. For each season from {seasons[0]} to {seasons[-1]}, models are trained "
    f"only on seasons before it ({ev['train_start']} onward) and then predict every game of that season. "
    f"The default model is chosen by **{ev['selection_rule']}**: "
    f"**{MODEL_NAMES[ev['default_model']]}**."
)

pooled = ev["pooled"]
rows = []
for m in models + ["market"]:
    r = pooled[m]
    rows.append({"Model": MODEL_NAMES.get(m, "Betting market (reference only)"), "Games": r["n"],
                 "Log loss": r["log_loss"], "Brier": r["brier"], "ROC-AUC": r["roc_auc"], "Accuracy": r["accuracy"]})
tbl = pd.DataFrame(rows)
st.dataframe(tbl, hide_index=True, width="stretch",
             column_config={"Log loss": st.column_config.NumberColumn(format="%.4f"),
                            "Brier": st.column_config.NumberColumn(format="%.4f"),
                            "ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                            "Accuracy": st.column_config.NumberColumn(format="%.3f")})
st.caption("Lower log loss and Brier are better. The betting-market row converts closing moneylines to no-vig "
           "probabilities. It is a benchmark only: the simulator never uses betting lines, because lines do not "
           "exist for games weeks in the future.")

cur = [r for r in ev["by_season"] if r["season"] == ev["current_season"]]
if cur:
    st.markdown(f"**{ev['current_season']} season so far** (live out-of-sample, models trained through "
                f"{ev['current_season'] - 1}):")
    st.dataframe(pd.DataFrame([{"Model": MODEL_NAMES.get(r["model"], "Betting market (reference only)"),
                                "Games": r["n"], "Log loss": round(r["log_loss"], 4), "Brier": round(r["brier"], 4),
                                "Accuracy": round(r["accuracy"], 3)} for r in cur]),
                 hide_index=True, width="stretch")

a, b = st.columns(2)
a.plotly_chart(charts.calibration_chart(ev["calibration"], models + ["market"]), width="stretch")
b.plotly_chart(charts.roc_chart(ev["roc"], {m: pooled[m]["roc_auc"] for m in models + ["market"]},
                                models + ["market"]), width="stretch")

metric = st.radio("Backtest metric by season", ["log_loss", "brier", "accuracy", "roc_auc"], horizontal=True,
                  format_func=lambda m: m.replace("_", " ").title())
st.plotly_chart(charts.by_season_chart(ev["by_season"], metric, models + ["market"]), width="stretch")

st.subheader("Feature importance")
c1, c2 = st.columns(2)
imp = ev["importance"]
c1.plotly_chart(charts.importance_chart(imp["logreg_std_coef"], FEATURE_LABELS,
                                        "Logistic regression: standardized coefficients", True),
                width="stretch")
c2.plotly_chart(charts.importance_chart({k: v for k, v in imp["xgboost_gain"].items() if v > 0}, FEATURE_LABELS,
                                        "XGBoost: total gain", False), width="stretch")
st.caption("Coefficients are per standard deviation of each (home minus away) feature; positive favours the home "
           "team. Correlated features share credit, so individual values should not be over-read.")

st.subheader("Methodology")
ep = ev["elo_params"]
tie = ev["tie_model"]
sm = ev["score_model"]
st.markdown(f"""
**Data.** nflverse schedules, team box scores (EPA) and passer stats from 1999 onward via `nflreadpy`. Features
before 2010 are only used as warm-up history.

**Model A: Elo.** All teams start at 1500 in 1999. K = {ep['k']:g}, home edge = {ep['hfa']:g} Elo points (none at
neutral sites), margin-of-victory multiplier with autocorrelation correction, {ep['revert']:.0%} regression to 1500
between seasons. The parameters were grid-searched on 2002-2009 only, so the evaluation seasons never influenced them.

**Models B and C.** Logistic regression (L2, C = {ev['logreg_C']:g}) and XGBoost
({', '.join(f'{k}={v}' for k, v in ev['xgb_params'].items())}), tuned with season-based time-series CV that
validates on {', '.join(map(str, XGB_TUNE_VALID_SEASONS))}. Features: Elo difference, home field, rest
difference, division/playoff flags, exponentially weighted (half-life 8 games) points for, against and differential,
offensive and defensive EPA/play, passing EPA/dropback, turnover margin, last-5 win rate, season-to-date point
differential, and a starting-QB rating (shrunk, decayed EPA/dropback of the listed or most recent starter). Every
feature uses only games completed before the game being predicted.

**Ties.** P(tie) = {tie['base_rate']:.4f} × closeness / mean closeness, closeness = 4p(1-p), from {tie['n_ties']}
ties in {tie['n_games']:,} regular-season games since {tie['since_season']}. Postseason games cannot tie.

**Scores** (only for points-based tiebreakers): margin ~ Normal(σ·Φ⁻¹(p), σ = {sm['margin_sd']:.1f}) truncated to the
sampled winner, total ~ Normal({sm['total_mean']:.1f}, {sm['total_sd']:.1f}).

**Limitations.** Team strength is frozen at today's value for the rest of the season (no in-season updating within a
simulation). Injuries are only reflected through the listed starting QB and recent results. Net-touchdown
tiebreakers are not simulated (they fall through to a seeded coin toss). The models are trained on all games
equally; nothing accounts for teams resting starters in week 18.
""")
