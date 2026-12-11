"""Vectorized postseason simulation (current 14-team format).

Per conference: seed 1 has a bye; wild card round is 2v7, 3v6, 4v5 at the higher
seed. Divisional round is reseeded: seed 1 hosts the lowest remaining seed, the other
two winners meet at the higher seed. The higher remaining seed hosts the conference
championship. The Super Bowl is at a neutral site. Postseason games cannot tie: the
model's P(win | no tie) is used directly.

Completed real postseason games are respected through ``forced`` (round, home, away)
-> winner matrices so a simulation during the playoffs starts from reality.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROUNDS = {"WC": 0, "DIV": 1, "CON": 2, "SB": 3}


@dataclass
class PlayoffResult:
    seeds: np.ndarray  # [B, 2, 7] team index
    wc_games: np.ndarray  # [B, 2, 3, 2] (home, away)
    wc_win: np.ndarray  # [B, 2, 3]
    div_games: np.ndarray  # [B, 2, 2, 2]
    div_win: np.ndarray  # [B, 2, 2]
    conf_games: np.ndarray  # [B, 2, 2]
    conf_win: np.ndarray  # [B, 2]
    sb_teams: np.ndarray  # [B, 2] (AFC, NFC)
    champion: np.ndarray  # [B]

    def max_round(self, n_teams: int = 32) -> np.ndarray:
        """[B, 32]: 0 missed, 1 made playoffs, 2 divisional, 3 conference, 4 Super Bowl, 5 champion."""
        B = self.seeds.shape[0]
        r = np.zeros((B, n_teams), dtype=np.int8)
        rows = np.arange(B)[:, None]
        r[rows, self.seeds.reshape(B, -1)] = 1
        r[rows, self.div_games.reshape(B, -1)] = 2
        r[rows, self.conf_games.reshape(B, -1)] = 3
        r[rows, self.sb_teams] = 4
        r[np.arange(B), self.champion] = 5
        return r


def no_forced() -> np.ndarray:
    return np.full((4, 32, 32), -1, dtype=np.int64)


def _play(home, away, p_matrix, forced_round, rng):
    """Winner of each (home, away) pair; honours forced results in either orientation."""
    p = p_matrix[home, away]
    win_home = rng.random(home.shape) < p
    winner = np.where(win_home, home, away)
    f = forced_round[home, away]
    return np.where(f >= 0, f, winner)


def simulate_playoffs(seeds: np.ndarray, p_home: np.ndarray, p_neutral: np.ndarray,
                      rng: np.random.Generator, forced: np.ndarray | None = None) -> PlayoffResult:
    """``p_home[a, b]`` = P(a beats b at a's stadium); ``p_neutral[a, b]`` on a neutral field."""
    if forced is None:
        forced = no_forced()
    B = seeds.shape[0]
    # seed numbers (0-based) to team index
    wc_hi = np.array([1, 2, 3])
    wc_lo = np.array([6, 5, 4])
    wc_home = seeds[:, :, wc_hi]
    wc_away = seeds[:, :, wc_lo]
    wc_win = _play(wc_home, wc_away, p_home, forced[0], rng)
    won_hi = wc_win == wc_home
    winner_seed = np.where(won_hi, wc_hi[None, None, :], wc_lo[None, None, :])  # [B, 2, 3]

    s = np.sort(winner_seed, axis=2)  # lowest seed number = best
    div_home_seed = np.stack([np.zeros_like(s[:, :, 0]), s[:, :, 0]], axis=2)  # [B, 2, 2]
    div_away_seed = np.stack([s[:, :, 2], s[:, :, 1]], axis=2)
    div_home = np.take_along_axis(seeds, div_home_seed, axis=2)
    div_away = np.take_along_axis(seeds, div_away_seed, axis=2)
    div_win = _play(div_home, div_away, p_home, forced[1], rng)
    div_win_seed = np.where(div_win == div_home, div_home_seed, div_away_seed)

    c_home_seed = div_win_seed.min(axis=2)
    c_away_seed = div_win_seed.max(axis=2)
    c_home = np.take_along_axis(seeds, c_home_seed[:, :, None], axis=2)[:, :, 0]
    c_away = np.take_along_axis(seeds, c_away_seed[:, :, None], axis=2)[:, :, 0]
    conf_win = _play(c_home, c_away, p_home, forced[2], rng)

    afc, nfc = conf_win[:, 0], conf_win[:, 1]
    champ = _play(afc, nfc, p_neutral, forced[3], rng)

    return PlayoffResult(
        seeds=seeds,
        wc_games=np.stack([wc_home, wc_away], axis=3),
        wc_win=wc_win,
        div_games=np.stack([div_home, div_away], axis=3),
        div_win=div_win,
        conf_games=np.stack([c_home, c_away], axis=2),
        conf_win=conf_win,
        sb_teams=conf_win.copy(),
        champion=champ,
    )


def forced_from_schedule(post_games, team_index: dict[str, int]) -> np.ndarray:
    """Forced-winner matrices from completed real postseason games."""
    f = no_forced()
    done = post_games[post_games["home_score"].notna() & post_games["away_score"].notna()]
    for _, g in done.iterrows():
        r = ROUNDS[g["game_type"]]
        h, a = team_index[g["home_team"]], team_index[g["away_team"]]
        w = h if g["home_score"] > g["away_score"] else a
        f[r, h, a] = w
        f[r, a, h] = w
    return f
