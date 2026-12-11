"""Plotly figures with one consistent dark / purple / gold style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import BG, GOLD, MUTED, PANEL, PURPLE, PURPLE_LIGHT, TEXT, VIKINGS
from src.models import MODEL_NAMES

GRID = "#2A2238"
MODEL_COLORS = {"elo": "#8C7BA8", "logreg": GOLD, "xgboost": PURPLE_LIGHT, "ensemble": "#4FB3BF",
                "market": "#6F6A78"}


def style(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=10, r=10, t=40, b=10))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(color=TEXT, size=12),
        hoverlabel=dict(bgcolor=PANEL, font_color=TEXT, bordercolor=PURPLE_LIGHT), **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def _bar_colors(teams, highlight):
    return [GOLD if t in highlight else PURPLE_LIGHT for t in teams]


def probability_bars(df: pd.DataFrame, col: str, se_col: str | None, title: str, highlight=(VIKINGS,),
                     top: int | None = None, labels: bool = False) -> go.Figure:
    d = df.sort_values(col, ascending=True)
    if top:
        d = d.tail(top)
    err = dict(type="data", array=1.96 * d[se_col], color=MUTED, thickness=1) if se_col else None
    fig = go.Figure(
        go.Bar(
            x=d[col], y=d["team"], orientation="h", marker_color=_bar_colors(d["team"], highlight), error_x=err,
            customdata=np.stack([d["name"], d[col] * 100], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>" + title + ": %{customdata[1]:.2f}%<extra></extra>",
            text=[f"{v:.1%}" for v in d[col]] if labels else None, textposition="outside", cliponaxis=False,
        )
    )
    style(fig, height=max(300, 22 * len(d) + 60), title=title)
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    return fig


def win_distribution(summary, team: int, games: int = 17) -> go.Figure:
    counts = summary.record_counts[team].sum(axis=1)[: games + 1]
    wins = np.arange(len(counts))
    p = counts / summary.n
    champ = summary.champ_by_wins[team][: games + 1]
    made = summary.playoff_by_wins[team][: games + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        p_made = np.where(counts > 0, made / counts, np.nan)
        p_champ = np.where(counts > 0, champ / counts, np.nan)
    fig = go.Figure(
        go.Bar(
            x=wins, y=p, marker_color=PURPLE_LIGHT, customdata=np.stack([p * 100, p_made * 100, p_champ * 100], 1),
            hovertemplate="%{x} wins<br>Share of seasons: %{customdata[0]:.1f}%<br>Playoffs given this many wins: "
                          "%{customdata[1]:.1f}%<br>Title given this many wins: %{customdata[2]:.2f}%<extra></extra>",
        )
    )
    style(fig, height=330, title="Distribution of simulated final win totals")
    fig.update_xaxes(title="Final regular-season wins", dtick=1)
    fig.update_yaxes(tickformat=".0%", title="Share of simulations")
    return fig


def champ_by_record(summary, team: int, games: int = 17) -> go.Figure:
    counts = summary.record_counts[team].sum(axis=1)[: games + 1]
    champ = summary.champ_by_wins[team][: games + 1]
    made = summary.playoff_by_wins[team][: games + 1]
    keep = counts >= max(20, summary.n * 0.002)
    wins = np.arange(len(counts))[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        pc = champ[keep] / counts[keep]
        pm = made[keep] / counts[keep]
    fig = go.Figure()
    fig.add_bar(x=wins, y=pm, name="Make playoffs", marker_color=PURPLE)
    fig.add_bar(x=wins, y=pc, name="Win Super Bowl", marker_color=GOLD)
    fig.update_traces(hovertemplate="%{x} wins: %{y:.1%}<extra>%{fullData.name}</extra>")
    style(fig, height=330, title="Outcome probability by final win total", barmode="group",
          legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(title="Final regular-season wins", dtick=1)
    fig.update_yaxes(tickformat=".0%")
    return fig


def elo_history(history: pd.DataFrame, teams: list[str], names: dict, start_season: int) -> go.Figure:
    fig = go.Figure()
    palette = [GOLD, PURPLE_LIGHT, "#4FB3BF", "#C9C2D6"]
    for i, t in enumerate(teams):
        h = history[(history["team"] == t) & (history["season"] >= start_season)]
        fig.add_scatter(x=h["gameday"], y=h["elo_post"], mode="lines", name=t,
                        line=dict(color=palette[i % len(palette)], width=2 if i == 0 else 1.5),
                        hovertemplate=f"{names.get(t, t)}<br>%{{x|%b %d, %Y}}: %{{y:.0f}}<extra></extra>")
    fig.add_hline(y=1500, line_dash="dot", line_color=MUTED, annotation_text="League average (1500)",
                  annotation_font_color=MUTED)
    style(fig, height=360, title="Elo rating history", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(title="Elo rating")
    return fig


def matchup_heatmap(P: np.ndarray, teams: list[str], order: list[int]) -> go.Figure:
    m = P[np.ix_(order, order)].copy()
    np.fill_diagonal(m, np.nan)
    labels = [teams[i] for i in order]
    fig = go.Figure(
        go.Heatmap(
            z=m, x=labels, y=labels, zmin=0, zmax=1,
            colorscale=[[0, "#1B1426"], [0.5, PURPLE], [1, GOLD]],
            hovertemplate="%{y} beats %{x} (neutral field): %{z:.1%}<extra></extra>",
            colorbar=dict(tickformat=".0%", title="P(row wins)"),
        )
    )
    style(fig, height=720, title="Neutral-site matchup probabilities (row team beats column team)")
    fig.update_xaxes(side="top", tickangle=-90)
    fig.update_yaxes(autorange="reversed")
    return fig


def scenario_dumbbell(df: pd.DataFrame, before: str, after: str, title: str, top: int = 12) -> go.Figure:
    d = df.head(top).iloc[::-1]
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_scatter(x=[r[before], r[after]], y=[r["team"], r["team"]], mode="lines",
                        line=dict(color=GRID, width=4), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=d[before], y=d["team"], mode="markers", name="Original", marker=dict(color=MUTED, size=11),
                    hovertemplate="%{y} original: %{x:.1%}<extra></extra>")
    fig.add_scatter(x=d[after], y=d["team"], mode="markers", name="Scenario (conditional)",
                    marker=dict(color=GOLD, size=11), hovertemplate="%{y} scenario: %{x:.1%}<extra></extra>")
    style(fig, height=max(300, 30 * len(d) + 100), title=title,
          legend=dict(orientation="h", yanchor="top", y=-0.08, x=0), margin=dict(l=10, r=10, t=40, b=40))
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1.02])
    return fig


def division_projection(df: pd.DataFrame, division: str) -> go.Figure:
    d = df[df["division_name"] == division].sort_values("exp_wins", ascending=False)
    fig = go.Figure()
    fig.add_bar(y=d["team"], x=d["seed_1"], name="#1 seed (bye)", orientation="h", marker_color=GOLD)
    fig.add_bar(y=d["team"], x=d["division"] - d["seed_1"], name="Division title, seeds 2-4", orientation="h",
                marker_color="#B08D2A")
    fig.add_bar(y=d["team"], x=d["wildcard"], name="Wild card", orientation="h", marker_color=PURPLE_LIGHT)
    fig.add_bar(y=d["team"], x=d["miss_playoffs"], name="Miss playoffs", orientation="h", marker_color="#2A2238")
    fig.update_traces(hovertemplate="%{y}: %{x:.1%}<extra>%{fullData.name}</extra>")
    style(fig, height=230, title=division, barmode="stack", showlegend=False, margin=dict(l=10, r=10, t=36, b=6))
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(autorange="reversed")
    return fig


def calibration_chart(cal: dict, models: list[str]) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot"), name="Perfect",
                    hoverinfo="skip")
    for m in models:
        rows = cal[m]
        fig.add_scatter(
            x=[r["mean_pred"] for r in rows], y=[r["observed"] for r in rows], mode="lines+markers",
            name=MODEL_NAMES.get(m, "Market (reference)"), line=dict(color=MODEL_COLORS[m]),
            customdata=[r["n"] for r in rows],
            hovertemplate="Predicted %{x:.1%} → observed %{y:.1%} (n=%{customdata})<extra>%{fullData.name}</extra>",
        )
    style(fig, height=400, title="Calibration (pooled out-of-sample backtest)", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(title="Predicted P(home win)", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Observed home win rate", tickformat=".0%", range=[0, 1])
    return fig


def roc_chart(roc: dict, auc: dict, models: list[str]) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot"), name="Chance",
                    hoverinfo="skip")
    for m in models:
        fig.add_scatter(x=roc[m]["fpr"], y=roc[m]["tpr"], mode="lines",
                        name=f"{MODEL_NAMES.get(m, 'Market (reference)')} (AUC {auc[m]:.3f})",
                        line=dict(color=MODEL_COLORS[m]),
                        hovertemplate="FPR %{x:.2f}, TPR %{y:.2f}<extra>%{fullData.name}</extra>")
    style(fig, height=400, title="ROC curves (pooled out-of-sample backtest)", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    return fig


def by_season_chart(rows: list[dict], metric: str, models: list[str]) -> go.Figure:
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for m in models:
        d = df[df["model"] == m]
        fig.add_scatter(x=d["season"], y=d[metric], mode="lines+markers", name=MODEL_NAMES.get(m, "Market (reference)"),
                        line=dict(color=MODEL_COLORS[m], dash="dot" if m == "market" else "solid"),
                        hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>")
    style(fig, height=360, title=f"Backtest {metric.replace('_', ' ')} by season (lower is better)"
          if metric in ("log_loss", "brier") else f"Backtest {metric} by season",
          legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(dtick=1)
    return fig


def importance_chart(values: dict, labels: dict, title: str, signed: bool) -> go.Figure:
    s = pd.Series(values)
    s = s.reindex(s.abs().sort_values().index)
    fig = go.Figure(go.Bar(
        x=s.values, y=[labels.get(k, k) for k in s.index], orientation="h",
        marker_color=[GOLD if v >= 0 else PURPLE_LIGHT for v in s.values] if signed else PURPLE_LIGHT,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    style(fig, height=max(300, 22 * len(s) + 60), title=title)
    return fig


# ----------------------------------------------------------------------------- bracket

def bracket_figure(br: dict, league, p_site: np.ndarray, p_neutral: np.ndarray, title: str) -> go.Figure:
    """Bracket with AFC on the left and NFC on the right. Hover a game for the model's odds."""
    from src.reports import bracket_games

    games = bracket_games(br)
    teams = league.teams
    fig = go.Figure()
    xs = {0: [0, 1, 2], 1: [6, 5, 4]}
    W, H = 0.9, 0.62
    hover_x, hover_y, hover_t = [], [], []

    def seed_of(c, t):
        return list(br["seeds"][c]).index(t) + 1

    def box(x, y, top, bottom, winner, c_top, c_bot, p_top, site):
        fig.add_shape(type="rect", x0=x - W / 2, x1=x + W / 2, y0=y - H / 2, y1=y + H / 2,
                      line=dict(color=GRID), fillcolor=PANEL)
        for t, dy, c in ((top, 0.15, c_top), (bottom, -0.15, c_bot)):
            win = t == winner
            fig.add_annotation(x=x - W / 2 + 0.05, y=y + dy, xanchor="left", showarrow=False,
                               text=f"<b>{teams[t]}</b>" if win else teams[t],
                               font=dict(color=GOLD if win else MUTED, size=13))
            fig.add_annotation(x=x + W / 2 - 0.05, y=y + dy, xanchor="right", showarrow=False,
                               text=f"({seed_of(c, t)})" if c is not None else "",
                               font=dict(color=MUTED, size=11))
        hover_x.append(x)
        hover_y.append(y)
        hover_t.append(f"{teams[top]} vs {teams[bottom]} ({site})<br>Model: {teams[top]} {p_top:.0%} · "
                       f"{teams[bottom]} {1 - p_top:.0%}<br>Winner in this bracket: <b>{teams[winner]}</b>")

    for c in (0, 1):
        x_wc, x_div, x_conf = xs[c]
        s1 = br["seeds"][c][0]
        fig.add_annotation(x=x_wc, y=4.6, text=f"Bye: <b>{teams[s1]}</b> (1)", showarrow=False,
                           font=dict(color=GOLD, size=12))
        for j, (h, a) in enumerate(games["wc"][c]):
            box(x_wc, 3.4 - 1.3 * j, h, a, br["wc_win"][c][j], c, c, p_site[h, a], f"at {teams[h]}")
        for j, (h, a) in enumerate(games["div"][c]):
            box(x_div, 3.0 - 2.2 * j, h, a, br["div_win"][c][j], c, c, p_site[h, a], f"at {teams[h]}")
        h, a = games["conf"][c]
        box(x_conf, 1.9, h, a, br["conf_win"][c], c, c, p_site[h, a], f"at {teams[h]}")
    afc, nfc = games["sb"]
    fig.add_shape(type="rect", x0=3 - W / 2, x1=3 + W / 2, y0=1.9 - H / 2, y1=1.9 + H / 2,
                  line=dict(color=GOLD), fillcolor=PANEL)
    for t, dy, c in ((afc, 0.15, 0), (nfc, -0.15, 1)):
        win = t == br["champion"]
        fig.add_annotation(x=3 - W / 2 + 0.05, y=1.9 + dy, xanchor="left", showarrow=False,
                           text=f"<b>{teams[t]}</b>" if win else teams[t], font=dict(color=GOLD if win else MUTED))
        fig.add_annotation(x=3 + W / 2 - 0.05, y=1.9 + dy, xanchor="right", showarrow=False,
                           text=f"({seed_of(c, t)})", font=dict(color=MUTED, size=11))
    hover_x.append(3)
    hover_y.append(1.9)
    hover_t.append(f"Super Bowl (neutral site)<br>Model: {teams[afc]} {p_neutral[afc, nfc]:.0%} · "
                   f"{teams[nfc]} {p_neutral[nfc, afc]:.0%}")
    fig.add_annotation(x=3, y=2.65, text="SUPER BOWL", showarrow=False, font=dict(color=GOLD, size=12))
    fig.add_annotation(x=3, y=1.05, text=f"Champion<br><b>{league.names[br['champion']]}</b>", showarrow=False,
                       font=dict(color=GOLD, size=14))
    for x, lab in ((0, "AFC Wild Card"), (1, "AFC Divisional"), (2, "AFC Championship"),
                   (4, "NFC Championship"), (5, "NFC Divisional"), (6, "NFC Wild Card")):
        fig.add_annotation(x=x, y=-0.75, text=lab, showarrow=False, font=dict(color=MUTED, size=11))
    fig.add_scatter(x=hover_x, y=hover_y, mode="markers", marker=dict(size=60, opacity=0, symbol="square"),
                    hovertext=hover_t, hoverinfo="text", showlegend=False)
    style(fig, height=470, title=title)
    fig.update_xaxes(visible=False, range=[-0.55, 6.55])
    fig.update_yaxes(visible=False, range=[-1.0, 4.9])
    return fig
