"""Model A: Elo ratings.

* every franchise starts at 1500 in 1999 (the first nflverse season)
* ratings update after every completed game (regular season and playoffs)
* home-field advantage is added to the home rating unless the site is neutral
* margin of victory scales the update (FiveThirtyEight-style multiplier with
  autocorrelation correction)
* between seasons each rating regresses part of the way back to the mean
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

MEAN_RATING = 1500.0


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    hfa: float = 48.0
    revert: float = 1 / 3  # fraction of distance to the mean removed each offseason

    def to_dict(self) -> dict:
        return asdict(self)


def win_prob(diff: np.ndarray | float) -> np.ndarray | float:
    """P(team A wins | not a tie) given rating difference A - B (home edge included)."""
    return 1.0 / (1.0 + np.power(10.0, -np.asarray(diff) / 400.0))


def mov_multiplier(margin: float, winner_diff: float) -> float:
    m = max(abs(margin), 1.0)  # ties use the smallest multiplier rather than zero
    return math.log(m + 1.0) * (2.2 / (winner_diff * 0.001 + 2.2))


@dataclass
class EloRun:
    pregame: pd.DataFrame  # game_id, elo_home_pre, elo_away_pre, elo_p_home
    history: pd.DataFrame  # team, season, gameday, game_id, elo_post
    ratings: dict[str, float]  # ratings after the last completed game (no offseason regression applied)
    last_season: dict[str, int]
    params: EloParams

    def current_rating(self, team: str, season: int) -> float:
        r = self.ratings.get(team, MEAN_RATING)
        if self.last_season.get(team, season) < season:
            r = MEAN_RATING + (r - MEAN_RATING) * (1 - self.params.revert)
        return r


def run_elo(games: pd.DataFrame, params: EloParams = EloParams()) -> EloRun:
    """Walk through ``games`` chronologically.

    ``games`` must be sorted by date and contain season, game_id, gameday, home_team,
    away_team, home_score, away_score, location. Games without a score receive
    pregame ratings (the current ratings) but do not update anything, so future
    games are predicted from information available today.
    """
    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    pre_h = np.empty(len(games))
    pre_a = np.empty(len(games))
    hist_rows = []

    seasons = games["season"].to_numpy()
    homes = games["home_team"].to_numpy()
    aways = games["away_team"].to_numpy()
    hs = games["home_score"].to_numpy(dtype=float)
    as_ = games["away_score"].to_numpy(dtype=float)
    neutral = (games["location"].to_numpy() == "Neutral")
    ids = games["game_id"].to_numpy()
    days = games["gameday"].to_numpy()

    def get(team: str, season: int) -> float:
        r = ratings.get(team, MEAN_RATING)
        ls = last_season.get(team)
        if ls is not None and ls < season:
            r = MEAN_RATING + (r - MEAN_RATING) * (1 - params.revert)
            ratings[team] = r
            last_season[team] = season
        return r

    for i in range(len(games)):
        s, h, a = int(seasons[i]), homes[i], aways[i]
        rh, ra = get(h, s), get(a, s)
        pre_h[i], pre_a[i] = rh, ra
        if np.isnan(hs[i]) or np.isnan(as_[i]):
            continue
        edge = 0.0 if neutral[i] else params.hfa
        diff = rh + edge - ra
        p = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        margin = hs[i] - as_[i]
        actual = 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)
        winner_diff = diff if margin >= 0 else -diff
        shift = params.k * mov_multiplier(margin, winner_diff) * (actual - p)
        ratings[h] = rh + shift
        ratings[a] = ra - shift
        last_season[h] = last_season[a] = s
        hist_rows.append((h, s, days[i], ids[i], ratings[h]))
        hist_rows.append((a, s, days[i], ids[i], ratings[a]))

    edge = np.where(neutral, 0.0, params.hfa)
    pregame = pd.DataFrame(
        {
            "game_id": ids,
            "elo_home_pre": pre_h,
            "elo_away_pre": pre_a,
            "elo_p_home": win_prob(pre_h + edge - pre_a),
        }
    )
    history = pd.DataFrame(hist_rows, columns=["team", "season", "gameday", "game_id", "elo_post"])
    return EloRun(pregame, history, ratings, last_season, params)


def tune_elo(games: pd.DataFrame, seasons: tuple[int, int]) -> tuple[EloParams, pd.DataFrame]:
    """Grid-search K, home edge and offseason regression on log loss over ``seasons``.

    Only those seasons are scored, so later (evaluation) seasons never influence
    the parameters.
    """
    lo, hi = seasons
    mask = (games["season"] >= lo) & (games["season"] <= hi) & games["home_score"].notna()
    mask &= games["home_score"] != games["away_score"]
    y = (games.loc[mask, "home_score"] > games.loc[mask, "away_score"]).to_numpy(float)
    rows = []
    best, best_ll = None, np.inf
    for k in (15.0, 20.0, 25.0, 30.0):
        for hfa in (30.0, 45.0, 60.0, 75.0):
            for revert in (0.25, 1 / 3, 0.5, 2 / 3):
                prm = EloParams(k, hfa, revert)
                p = run_elo(games, prm).pregame.loc[mask.to_numpy(), "elo_p_home"].to_numpy()
                p = np.clip(p, 1e-6, 1 - 1e-6)
                ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
                rows.append({"k": k, "hfa": hfa, "revert": revert, "log_loss": ll})
                if ll < best_ll:
                    best, best_ll = prm, ll
    return best, pd.DataFrame(rows).sort_values("log_loss")
