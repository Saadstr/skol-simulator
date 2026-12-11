"""Leakage-free pregame features.

All team features are *states*: exponentially weighted summaries of a team's
completed games. A game's features are the states of both teams as of their
last completed game strictly before the game date (``merge_asof`` with
``allow_exact_matches=False``). Training rows and future games are therefore
built by exactly the same code path, and no feature can see the result of the
game it describes (see ``tests/test_features.py``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .elo import EloParams, EloRun, run_elo

HALFLIFE_GAMES = 8.0
QB_DECAY = 0.94  # per-game decay of a quarterback's passing record
QB_PRIOR_EPA = -0.05  # EPA/dropback assumed for a passer with no history
QB_PRIOR_WEIGHT = 150.0  # pseudo-dropbacks of the prior

STATE_COLS = [
    "pf", "pa", "pd", "off_epa", "def_epa", "pass_epa", "to_margin", "last5", "season_pd", "gp", "state_season",
]
DEFAULT_STATE = {
    "pf": 21.5, "pa": 21.5, "pd": 0.0, "off_epa": 0.0, "def_epa": 0.0, "pass_epa": 0.0,
    "to_margin": 0.0, "last5": 0.5, "season_pd": 0.0, "gp": 0.0,
}

LR_FEATURES = [
    "elo_diff", "home_field", "rest_diff", "div_game", "is_playoff",
    "pd_diff", "pf_diff", "pa_diff", "off_epa_diff", "def_epa_diff", "pass_epa_diff",
    "to_margin_diff", "last5_diff", "qb_diff", "season_pd_diff",
]
XGB_FEATURES = LR_FEATURES + [
    "home_elo", "away_elo", "home_off_epa", "away_off_epa", "home_def_epa", "away_def_epa",
    "home_qb", "away_qb", "home_gp", "away_gp", "week",
]
FEATURE_LABELS = {
    "elo_diff": "Elo difference", "home_field": "Home field", "rest_diff": "Rest-day difference",
    "div_game": "Division game", "is_playoff": "Playoff game", "pd_diff": "Point differential (EWM)",
    "pf_diff": "Points scored (EWM)", "pa_diff": "Points allowed (EWM)",
    "off_epa_diff": "Offensive EPA/play", "def_epa_diff": "Defensive EPA/play allowed",
    "pass_epa_diff": "Passing EPA/dropback", "to_margin_diff": "Turnover margin (EWM)",
    "last5_diff": "Last-5 win %", "qb_diff": "Starting QB rating", "season_pd_diff": "Season point diff/game",
    "home_elo": "Home Elo", "away_elo": "Away Elo", "home_off_epa": "Home off. EPA", "away_off_epa": "Away off. EPA",
    "home_def_epa": "Home def. EPA", "away_def_epa": "Away def. EPA", "home_qb": "Home QB rating",
    "away_qb": "Away QB rating", "home_gp": "Home games played", "away_gp": "Away games played", "week": "Week",
}


# ----------------------------------------------------------------------------- team states

def team_game_table(sched: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """One row per team per *completed* game with box-score and EPA totals."""
    g = sched[sched["home_score"].notna() & sched["away_score"].notna()]
    parts = []
    for side, opp in (("home", "away"), ("away", "home")):
        parts.append(
            pd.DataFrame(
                {
                    "game_id": g["game_id"].to_numpy(),
                    "season": g["season"].to_numpy(),
                    "gameday": g["gameday"].to_numpy(),
                    "team": g[f"{side}_team"].to_numpy(),
                    "opp": g[f"{opp}_team"].to_numpy(),
                    "pf": g[f"{side}_score"].to_numpy(float),
                    "pa": g[f"{opp}_score"].to_numpy(float),
                }
            )
        )
    tg = pd.concat(parts, ignore_index=True)
    tg["win"] = np.where(tg["pf"] > tg["pa"], 1.0, np.where(tg["pf"] < tg["pa"], 0.0, 0.5))

    ts = team_stats.copy()
    ts["off_epa_sum"] = ts["passing_epa"].fillna(0) + ts["rushing_epa"].fillna(0)
    ts["plays"] = ts["attempts"].fillna(0) + ts["sacks_suffered"].fillna(0) + ts["carries"].fillna(0)
    ts["dropbacks"] = ts["attempts"].fillna(0) + ts["sacks_suffered"].fillna(0)
    ts["pass_epa_sum"] = ts["passing_epa"].fillna(0)
    ts["giveaways"] = ts["passing_interceptions"].fillna(0) + ts["fumbles_lost_total"].fillna(0)
    ts = ts[["game_id", "team", "off_epa_sum", "plays", "dropbacks", "pass_epa_sum", "giveaways"]]
    ts = ts.drop_duplicates(["game_id", "team"])
    tg = tg.merge(ts, on=["game_id", "team"], how="left")
    opp = ts.rename(
        columns={"team": "opp", "off_epa_sum": "def_epa_sum", "plays": "def_plays", "giveaways": "takeaways"}
    )[["game_id", "opp", "def_epa_sum", "def_plays", "takeaways"]]
    tg = tg.merge(opp, on=["game_id", "opp"], how="left")
    tg = tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    return tg


def _ewm(grouped, col: str) -> pd.Series:
    return grouped[col].transform(lambda s: s.ewm(halflife=HALFLIFE_GAMES, ignore_na=True).mean())


def team_post_states(tg: pd.DataFrame) -> pd.DataFrame:
    """State of each team *after* each completed game."""
    tg = tg.copy()
    tg["pdiff"] = tg["pf"] - tg["pa"]
    tg["to_net"] = tg["takeaways"] - tg["giveaways"]
    gb = tg.groupby("team", sort=False)
    out = pd.DataFrame({"team": tg["team"], "gameday": tg["gameday"], "game_id": tg["game_id"]})
    out["pf"] = _ewm(gb, "pf")
    out["pa"] = _ewm(gb, "pa")
    out["pd"] = _ewm(gb, "pdiff")
    out["off_epa"] = _ewm(gb, "off_epa_sum") / _ewm(gb, "plays")
    out["def_epa"] = _ewm(gb, "def_epa_sum") / _ewm(gb, "def_plays")
    out["pass_epa"] = _ewm(gb, "pass_epa_sum") / _ewm(gb, "dropbacks")
    out["to_margin"] = _ewm(gb, "to_net")
    out["last5"] = gb["win"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    gbs = tg.groupby(["team", "season"], sort=False)
    out["gp"] = gbs.cumcount() + 1.0
    out["season_pd"] = gbs["pdiff"].cumsum() / out["gp"]
    out["state_season"] = tg["season"].to_numpy()
    return out


def attach_states(games: pd.DataFrame, states: pd.DataFrame, side: str) -> pd.DataFrame:
    """For each game, the ``side`` team's state as of its last completed game before the game date."""
    left = games[["game_id", "gameday", f"{side}_team", "season"]].rename(columns={f"{side}_team": "team"})
    left = left.reset_index().sort_values("gameday")
    right = states.sort_values("gameday")[["team", "gameday"] + STATE_COLS]
    merged = pd.merge_asof(left, right, on="gameday", by="team", allow_exact_matches=False, direction="backward")
    merged = merged.set_index("index").loc[games.index]
    # a new season resets season-to-date counters
    new_season = merged["state_season"].isna() | (merged["state_season"] < merged["season"])
    merged.loc[new_season, ["gp", "season_pd"]] = 0.0
    for c, v in DEFAULT_STATE.items():
        merged[c] = merged[c].fillna(v)
    return merged[STATE_COLS]


# ----------------------------------------------------------------------------- quarterbacks

def qb_post_ratings(qb_stats: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Decayed, shrunk EPA/dropback of every passer after each of his games."""
    q = qb_stats.dropna(subset=["player_id"]).merge(sched[["game_id", "gameday"]], on="game_id", how="inner")
    q = q.assign(
        db=q["attempts"].fillna(0) + q["sacks_suffered"].fillna(0),
        epa=q["passing_epa"].fillna(0),
    )
    q = q.sort_values(["player_id", "gameday"]).reset_index(drop=True)
    pid = q["player_id"].to_numpy()
    db = q["db"].to_numpy(float)
    epa = q["epa"].to_numpy(float)
    val = np.empty(len(q))
    s_db = s_epa = 0.0
    for i in range(len(q)):
        if i == 0 or pid[i] != pid[i - 1]:
            s_db = s_epa = 0.0
        s_db = QB_DECAY * s_db + db[i]
        s_epa = QB_DECAY * s_epa + epa[i]
        val[i] = (s_epa + QB_PRIOR_EPA * QB_PRIOR_WEIGHT) / (s_db + QB_PRIOR_WEIGHT)
    return pd.DataFrame({"player_id": pid, "gameday": q["gameday"].to_numpy(), "qb_rating": val,
                         "team": q["team"].to_numpy(), "db": db, "game_id": q["game_id"].to_numpy(),
                         "name": q["player_display_name"].to_numpy()})


def resolve_starters(games: pd.DataFrame, qb_post: pd.DataFrame) -> pd.DataFrame:
    """Starting QB id per side. Listed starters are used when nflverse has them; otherwise the
    passer with the most dropbacks in that game; for future games without a listing, the
    team's most recent starter."""
    games = games.copy()
    top = (
        qb_post.sort_values("db", ascending=False).drop_duplicates(["game_id", "team"])[["game_id", "team", "player_id"]]
    )
    last_starter = (
        qb_post.sort_values("db", ascending=False).drop_duplicates(["game_id", "team"])
        .sort_values("gameday").groupby("team")["player_id"].last()
    )
    for side in ("home", "away"):
        col = f"{side}_qb_id"
        if col not in games:
            games[col] = np.nan
        filled = games[["game_id", f"{side}_team"]].merge(
            top.rename(columns={"team": f"{side}_team", "player_id": "_top"}), on=["game_id", f"{side}_team"], how="left"
        )["_top"].to_numpy()
        games[col] = games[col].where(games[col].notna(), filled)
        games[col] = games[col].where(games[col].notna(), games[f"{side}_team"].map(last_starter))
    return games


def attach_qb(games: pd.DataFrame, qb_post: pd.DataFrame, side: str) -> np.ndarray:
    left = games[["gameday", f"{side}_qb_id"]].rename(columns={f"{side}_qb_id": "player_id"}).reset_index()
    left = left.dropna(subset=["player_id"]).sort_values("gameday")
    right = qb_post[["player_id", "gameday", "qb_rating"]].sort_values("gameday")
    merged = pd.merge_asof(left, right, on="gameday", by="player_id", allow_exact_matches=False, direction="backward")
    out = pd.Series(QB_PRIOR_EPA, index=games.index, dtype=float)
    out.loc[merged["index"].to_numpy()] = merged["qb_rating"].fillna(QB_PRIOR_EPA).to_numpy()
    return out.to_numpy()


# ----------------------------------------------------------------------------- assembly

def assemble(games: pd.DataFrame, hs: pd.DataFrame, as_: pd.DataFrame, elo_h, elo_a, qb_h, qb_a) -> pd.DataFrame:
    f = pd.DataFrame(index=games.index)
    f["elo_diff"] = np.asarray(elo_h) - np.asarray(elo_a)
    f["home_field"] = (games["location"] != "Neutral").astype(float).to_numpy()
    rest = (games["home_rest"].astype(float) - games["away_rest"].astype(float)).clip(-10, 10)
    f["rest_diff"] = rest.fillna(0.0).to_numpy()
    f["div_game"] = games["div_game"].fillna(0).astype(float).to_numpy()
    f["is_playoff"] = (games["game_type"] != "REG").astype(float).to_numpy()
    for c in ["pd", "pf", "pa", "off_epa", "def_epa", "pass_epa", "to_margin", "last5", "season_pd"]:
        f[f"{c}_diff"] = hs[c].to_numpy() - as_[c].to_numpy()
    f["qb_diff"] = np.asarray(qb_h) - np.asarray(qb_a)
    f["home_elo"] = np.asarray(elo_h)
    f["away_elo"] = np.asarray(elo_a)
    f["home_off_epa"], f["away_off_epa"] = hs["off_epa"].to_numpy(), as_["off_epa"].to_numpy()
    f["home_def_epa"], f["away_def_epa"] = hs["def_epa"].to_numpy(), as_["def_epa"].to_numpy()
    f["home_qb"], f["away_qb"] = np.asarray(qb_h), np.asarray(qb_a)
    f["home_gp"], f["away_gp"] = hs["gp"].to_numpy(), as_["gp"].to_numpy()
    f["week"] = games["week"].astype(float).to_numpy()
    return f


class FeatureBuilder:
    """Builds pregame features for historical, future and hypothetical games."""

    def __init__(self, schedules: pd.DataFrame, team_stats: pd.DataFrame, qb_stats: pd.DataFrame,
                 elo_params: EloParams = EloParams()):
        self.sched = schedules.reset_index(drop=True)
        self.elo: EloRun = run_elo(self.sched, elo_params)
        self.tg = team_game_table(self.sched, team_stats)
        self.states = team_post_states(self.tg)
        self.qb_post = qb_post_ratings(qb_stats, self.sched)
        self.sched = resolve_starters(self.sched, self.qb_post)

    def game_features(self, games: pd.DataFrame | None = None) -> pd.DataFrame:
        """Features for scheduled games (completed or not); index aligned with the schedule."""
        g = self.sched if games is None else games
        hs = attach_states(g, self.states, "home")
        as_ = attach_states(g, self.states, "away")
        pre = self.elo.pregame.set_index("game_id").loc[g["game_id"]]
        qb_h = attach_qb(g, self.qb_post, "home")
        qb_a = attach_qb(g, self.qb_post, "away")
        f = assemble(g, hs, as_, pre["elo_home_pre"].to_numpy(), pre["elo_away_pre"].to_numpy(), qb_h, qb_a)
        return f

    def training_frame(self, start_season: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Completed, non-tied games from ``start_season`` on: (features, y=home win, game info)."""
        s = self.sched
        m = s["home_score"].notna() & (s["season"] >= start_season) & (s["home_score"] != s["away_score"])
        games = s[m]
        X = self.game_features(games)
        y = (games["home_score"] > games["away_score"]).to_numpy(int)
        return X, y, games

    def current_qb(self, team: str) -> tuple[str | None, str | None, float]:
        q = self.qb_post
        top = q.sort_values("db", ascending=False).drop_duplicates(["game_id", "team"])
        rows = top[top["team"] == team].sort_values("gameday")
        if rows.empty:
            return None, None, QB_PRIOR_EPA
        pid = rows["player_id"].iloc[-1]
        mine = q[q["player_id"] == pid].sort_values("gameday")
        return pid, mine["name"].iloc[-1], float(mine["qb_rating"].iloc[-1])

    def hypothetical_games(self, teams: list[str], season: int, divisions: dict[str, str],
                           neutral: bool, game_type: str = "DIV") -> pd.DataFrame:
        """Every ordered pair (home, away) of ``teams`` as a hypothetical postseason game played today."""
        pairs = [(h, a) for h in teams for a in teams if h != a]
        day = self.sched["gameday"].max() + pd.Timedelta(days=60)
        g = pd.DataFrame(
            {
                "game_id": [f"hyp_{h}_{a}" for h, a in pairs],
                "season": season,
                "game_type": game_type,
                "week": 19,
                "gameday": day,
                "home_team": [h for h, _ in pairs],
                "away_team": [a for _, a in pairs],
                "location": "Neutral" if neutral else "Home",
                "home_rest": 7,
                "away_rest": 7,
                "div_game": [int(divisions[h] == divisions[a]) for h, a in pairs],
            }
        )
        qb_ids = {t: self.current_qb(t)[0] for t in teams}
        g["home_qb_id"] = g["home_team"].map(qb_ids)
        g["away_qb_id"] = g["away_team"].map(qb_ids)
        elo = {t: self.elo.current_rating(t, season) for t in teams}
        hs = attach_states(g, self.states, "home")
        as_ = attach_states(g, self.states, "away")
        qb_h = attach_qb(g, self.qb_post, "home")
        qb_a = attach_qb(g, self.qb_post, "away")
        X = assemble(g, hs, as_, g["home_team"].map(elo).to_numpy(), g["away_team"].map(elo).to_numpy(), qb_h, qb_a)
        X.index = pd.MultiIndex.from_tuples(pairs, names=["home", "away"])
        return X
